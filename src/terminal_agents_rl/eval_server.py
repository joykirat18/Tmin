"""Borrow parked GPUs for a server, returning them only after its workers exit."""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

from terminal_agents_rl.eval_config import EvalSpec


def server_command(spec: EvalSpec) -> list[str]:
    return [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        spec.model,
        "--revision",
        spec.revision,
        "--served-model-name",
        spec.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(spec.server.port),
        "--max-model-len",
        str(spec.agent.context_length),
        "--tensor-parallel-size",
        str(spec.server.resolved_tensor_parallel_size),
        "--data-parallel-size",
        str(spec.server.data_parallel_size),
        "--gpu-memory-utilization",
        str(spec.server.memory_fraction),
        "--max-num-seqs",
        str(spec.server.max_sequences),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        spec.server.tool_parser,
        "--reasoning-parser",
        spec.server.reasoning_parser,
        "--language-model-only",
        "--generation-config",
        "vllm",
        "--seed",
        str(spec.seed),
    ] + _adapter_flags(spec)


def _adapter_flags(spec: EvalSpec) -> list[str]:
    """Serve a LoRA adapter beside the base, under its own model id.

    The rank has to be declared to vLLM up front, and it is already recorded in
    the adapter, so read it there rather than repeating it in the evaluation
    configuration where the two could disagree.
    """
    if spec.adapter is None:
        return []
    return [
        "--enable-lora",
        "--max-lora-rank",
        str(spec.adapter_config()["r"]),
        "--max-loras",
        "1",
        "--lora-modules",
        f"{spec.served_name}={spec.adapter}",
    ]


def _interrupted(signum, frame):
    raise KeyboardInterrupt


def worker(run_dir: Path) -> None:
    """The parker watches this process; it outlives the whole vLLM process group."""
    spec = EvalSpec.model_validate_json((run_dir / "spec.json").read_text())
    signal.signal(signal.SIGTERM, _interrupted)
    signal.signal(signal.SIGINT, _interrupted)
    (run_dir / "server-worker.json").write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "gpu_inventory": gpu_inventory(),
                "environment_overrides": server_overrides(spec),
                "argv": server_command(spec),
            },
            indent=2,
        )
    )
    env = {k: v for k, v in os.environ.items() if k != "VLLM_PORT"}
    env.update(server_overrides(spec))
    process = subprocess.Popen(server_command(spec), env=env, start_new_session=True)
    try:
        code = process.wait()
        if code:
            raise RuntimeError(f"vLLM exited with code {code}")
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        _stop_group(process)


def server_overrides(spec: EvalSpec) -> dict[str, str]:
    # The sampler choice is reproducible even if the caller exports a different
    # vLLM default. FlashInfer's compiler is supplied by the project image.
    return {
        "VLLM_USE_FLASHINFER_SAMPLER": str(int(spec.server.flashinfer_sampler)),
        "PYTHONUNBUFFERED": "1",
    }


def validate_flashinfer_toolchain(spec: EvalSpec) -> None:
    """Fail before borrowing a GPU when FlashInfer cannot compile its sampler."""
    if not spec.server.flashinfer_sampler:
        return
    cuda_home = os.environ.get("CUDA_HOME")
    if not cuda_home:
        raise RuntimeError(
            "FlashInfer sampler requires CUDA_HOME; rebuild and use the project sandbox image"
        )
    toolkit = Path(cuda_home)
    nvcc = toolkit / "bin" / "nvcc"
    runtime_header = toolkit / "include" / "cuda_runtime_api.h"
    if not nvcc.is_file() or not os.access(nvcc, os.X_OK) or not runtime_header.is_file():
        raise RuntimeError(
            f"CUDA_HOME={toolkit} is not a complete CUDA toolkit with nvcc and runtime headers"
        )
    versions = {
        "nvcc": _nvcc_version(nvcc),
        "headers": _header_version(runtime_header),
        "PyTorch": _torch_cuda_version(),
    }
    if len(set(versions.values())) != 1:
        details = ", ".join(f"{name}={version}" for name, version in versions.items())
        raise RuntimeError(
            "FlashInfer sampler requires matching CUDA compiler, headers, and PyTorch; "
            f"found {details}. Set CUDA_HOME to the matching full toolkit."
        )


def _nvcc_version(nvcc: Path) -> str:
    output = subprocess.check_output([nvcc, "--version"], text=True, timeout=10)
    match = re.search(r"\brelease (\d+\.\d+)\b", output)
    if not match:
        raise RuntimeError(f"Could not determine CUDA version from {nvcc} --version")
    return match.group(1)


def _header_version(runtime_header: Path) -> str:
    match = re.search(r"^#define CUDART_VERSION\s+(\d+)", runtime_header.read_text(), re.MULTILINE)
    if not match:
        raise RuntimeError(f"Could not determine CUDA version from {runtime_header}")
    encoded = int(match.group(1))
    return f"{encoded // 1000}.{encoded % 1000 // 10}"


def _torch_cuda_version() -> str:
    import torch

    if torch.version.cuda is None:
        raise RuntimeError("FlashInfer sampler requires a CUDA-enabled PyTorch build")
    return torch.version.cuda


def gpu_inventory() -> str | None:
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not devices:
        return None
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--id",
            devices,
            "--query-gpu=index,uuid,name,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
        timeout=10,
    ).strip()


def _stop_group(process) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    _wait_for_api_exit(process)
    # Workers may outlive the API process. Never return the GPU while they do.
    import psutil

    while _group_has_workers(process.pid, psutil):
        time.sleep(1)


def _wait_for_api_exit(process) -> None:
    import psutil

    try:
        process.wait(timeout=30)
        return
    except subprocess.TimeoutExpired:
        pass
    # vLLM can ignore TERM/INT while awaiting startup after its engine exits.
    # First wait for its compute children; only then terminate the CPU API stub.
    while process.poll() is None:
        if _compute_children_gone(process.pid, psutil):
            process.send_signal(signal.SIGHUP)
            break
        time.sleep(1)
    process.wait()


def _compute_children_gone(pid: int, psutil) -> bool:
    try:
        children = psutil.Process(pid).children(recursive=True)
    except psutil.NoSuchProcess:
        return True
    for child in children:
        try:
            if child.status() == psutil.STATUS_ZOMBIE:
                continue
            if "multiprocessing.resource_tracker" not in " ".join(child.cmdline()):
                return False
        except psutil.NoSuchProcess:
            continue
    return True


def _group_has_workers(group: int, psutil) -> bool:
    for process in psutil.process_iter(["pid", "status"]):
        try:
            if os.getpgid(process.pid) == group and process.status() != psutil.STATUS_ZOMBIE:
                return True
        except (ProcessLookupError, psutil.NoSuchProcess):
            continue
    return False


def wait_ready(spec: EvalSpec, process) -> None:
    deadline = time.monotonic() + spec.server.startup_timeout
    url = f"http://127.0.0.1:{spec.server.port}/v1/models"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Server exited during startup; see server.log")
        try:
            response = httpx.get(url, timeout=5)
            response.raise_for_status()
            models = response.json()["data"]
            if any(m["id"] == spec.served_name for m in models):
                return
        except httpx.HTTPError:
            pass
        time.sleep(2)
    raise TimeoutError("Server did not become ready; see server.log")


def _gpu_allocation_prefix(spec: EvalSpec) -> list[str]:
    """Borrow GPUs through a `gpu-alloc` scheduler when one is installed.

    Without one, the server runs on the GPUs in ``CUDA_VISIBLE_DEVICES``; set it to
    ``spec.server.gpu_count`` free cards before starting an evaluation.
    """
    if shutil.which("gpu-alloc") is None:
        return []
    return ["gpu-alloc", "run", "-n", str(spec.server.gpu_count), "--"]


@contextmanager
def serving(spec: EvalSpec, run_dir: Path):
    import socket

    validate_flashinfer_toolchain(spec)
    # Refuse an occupied port before borrowing; never attach to an unrelated server.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", spec.server.port))
    with (run_dir / "server.log").open("w") as log:
        process = subprocess.Popen(
            [
                *_gpu_allocation_prefix(spec),
                sys.executable,
                "-m",
                "terminal_agents_rl.eval_server",
                str(run_dir),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_ready(spec, process)
            yield
        finally:
            _stop_worker(run_dir, process)


def _stop_worker(run_dir: Path, process) -> None:
    worker_file = run_dir / "server-worker.json"
    if worker_file.exists() and process.poll() is None:
        pid = json.loads(worker_file.read_text())["pid"]
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        process.terminate()
    process.wait(timeout=180)


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
