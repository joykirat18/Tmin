"""A fixed CUDA allocation owned by one training run, with no steady-state compute."""

import argparse
import ctypes
import json
import math
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def reserve(gib: float, ready: Path, device: str | None = None):
    if not gib:
        yield None
        return
    if not math.isfinite(gib) or gib < 0:
        raise ValueError("Buffer size must be finite and nonnegative")
    if ready.exists():
        raise FileExistsError(f"Buffer record already exists: {ready}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device) if device is not None else None
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "terminal_agents_rl.training_buffer",
            "hold",
            str(gib),
            str(ready),
            str(os.getpid()),
        ],
        stdin=subprocess.DEVNULL,
        env=env,
    )
    try:
        _wait_ready(process, ready)
        yield process
        if process.poll() is not None:
            raise RuntimeError("TRAINING_BUFFER exited during training; result is invalid")
    finally:
        process.terminate()
        process.wait(timeout=30)
        if ready.exists():
            record = json.loads(ready.read_text())
            record.update(status="released", released_at=time.time(), exit_code=process.returncode)
            ready.write_text(json.dumps(record, indent=2) + "\n")


def _wait_ready(process, ready):
    deadline = time.monotonic() + 120
    while not ready.exists():
        if process.poll() is not None:
            raise RuntimeError(f"TRAINING_BUFFER failed with exit {process.returncode}")
        if time.monotonic() >= deadline:
            raise TimeoutError("TRAINING_BUFFER did not become ready within 120s")
        time.sleep(0.1)


def hold(gib: float, ready: Path, parent: int):
    # Linux parent-death signal prevents a holder surviving an abruptly lost trainer.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "could not install parent-death signal")
    if os.getppid() != parent:
        raise RuntimeError("Trainer exited before buffer startup")
    import torch
    from setproctitle import setproctitle

    setproctitle("TRAINING_BUFFER")
    buffer = torch.empty(int(gib * 2**30), dtype=torch.uint8, device="cuda")
    buffer.zero_()
    torch.cuda.synchronize()
    record = {
        "status": "held",
        "pid": os.getpid(),
        "parent_pid": parent,
        "name": "TRAINING_BUFFER",
        "bytes": buffer.numel(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "allocated_bytes": torch.cuda.memory_allocated(),
    }
    temporary = ready.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(ready)
    print(f"TRAINING_BUFFER ready: {gib:g} GiB, pid={os.getpid()}", flush=True)
    while True:
        signal.pause()


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def _remember_children(process, owned):
    import psutil

    try:
        for child in psutil.Process(process.pid).children(recursive=True):
            owned[child.pid] = child
    except psutil.NoSuchProcess:
        pass


def _remember_group(group, owned):
    import psutil

    for child in psutil.process_iter():
        try:
            if os.getpgid(child.pid) == group:
                owned[child.pid] = child
        except (ProcessLookupError, psutil.NoSuchProcess):
            pass


def _stop_owned(process, owned):
    import psutil

    _remember_children(process, owned)
    _remember_group(process.pid, owned)
    # Signal descendants before wrappers, and keep the buffer/loan until all exit.
    for child in reversed(list(owned.values())):
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    if process.poll() is None:
        process.terminate()
    process.wait()
    pending = list(owned.values())
    while pending:
        _, pending = psutil.wait_procs(pending, timeout=1)
        pending = [p for p in pending if p.is_running() and p.status() != psutil.STATUS_ZOMBIE]


def run_command(command: list[str], gib: float, ready: Path, device: str) -> int:
    owned = {}
    previous = {sig: signal.signal(sig, _interrupt) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        with reserve(gib, ready, device) as holder:
            process = subprocess.Popen(command, start_new_session=True)
            try:
                while process.poll() is None:
                    _remember_children(process, owned)
                    if holder is not None and holder.poll() is not None:
                        raise RuntimeError("TRAINING_BUFFER exited; stopping training")
                    time.sleep(0.5)
                return process.returncode
            finally:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                _stop_owned(process, owned)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    worker = commands.add_parser("hold")
    worker.add_argument("gib", type=float)
    worker.add_argument("ready", type=Path)
    worker.add_argument("parent", type=int)
    runner = commands.add_parser("run")
    runner.add_argument("--settings", type=Path, required=True)
    runner.add_argument("--record", type=Path, required=True)
    runner.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "hold":
        hold(args.gib, args.ready, args.parent)
        return
    from terminal_agents_rl.launch_config import resolve_uuid

    settings = json.loads(args.settings.read_text())
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("A training command is required")
    device = resolve_uuid(settings["trainer_devices"][0])
    raise SystemExit(run_command(command, settings["training_buffer_gib"], args.record, device))


if __name__ == "__main__":
    main()
