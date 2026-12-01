"""Record what a pool-size scaling run ran on, so host effects stay measurable.

    provenance.py OUT_DIR N NODE_OVERLAY

Writes OUT_DIR/<host>-<UTC timestamp>.json: host, GPUs and driver, the repo and
prime-rl commits, torch/vLLM builds, the broker it talks to (URL, id, health),
the environment label (TARL_IMAGE_ID, optional), and the pinned model snapshot.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import socket
import subprocess
import sys
import urllib.request
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MODEL_REFS = "hub/models--Qwen--Qwen3.5-4B/refs/main"


def run(*cmd: str) -> str:
    try:
        return subprocess.check_output(cmd, text=True, timeout=30).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return ""


def broker() -> dict:
    url = os.environ.get("DSB_URL", "")
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=5) as response:
            health = json.load(response)
    except (OSError, ValueError):
        health = {}
    return {"url": url, "broker_id": health.get("broker_id"), "health": health}


def model_revision() -> str:
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    refs = home / MODEL_REFS
    return refs.read_text().strip() if refs.exists() else ""


def record(n: str, node: str) -> dict:
    gpus = run(
        "nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"
    )
    return {
        "time_utc": dt.datetime.now(dt.UTC).isoformat(),
        "host": socket.gethostname(),
        "n": n,
        "node_overlay": node,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpus": gpus.splitlines(),
        "repo_commit": run("git", "-C", str(REPO), "rev-parse", "HEAD"),
        "repo_dirty": bool(
            run("git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no")
        ),
        "prime_rl_commit": run(
            "git",
            "-C",
            os.environ.get("TARL_PRIME_RL_DIR", str(REPO / "third_party/prime-rl")),
            "rev-parse",
            "HEAD",
        ),
        "torch": version("torch"),
        "vllm": version("vllm"),
        "flash_attn": version("flash-attn"),
        "docker_sandbox_broker_client": version("docker-sandbox-broker"),
        "broker": broker(),
        "image_id": os.environ.get("TARL_IMAGE_ID", "native"),
        "model_revision": model_revision(),
    }


def main() -> None:
    out, n, node = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    entry = record(n, node)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    path = out / f"{socket.gethostname().split('.')[0]}-{stamp}.json"
    path.write_text(json.dumps(entry, indent=2) + "\n")
    print(f"provenance: {path}")


if __name__ == "__main__":
    main()
