"""Materialise Recursive Task Synthesis as a Harbor task tree."""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

from pydantic import BaseModel

DATASET = "Zhongzhi1228/Recursive-Task-Synthesis"
REVISION = "be44f96808d5a9b599d5cb024341ff00091adeb7"
EXPECTED_TASKS = 37_484


class PreparationReport(BaseModel):
    """The durable task tree produced from the published shards."""

    tree: Path
    tasks: int


def prepare(destination: Path) -> PreparationReport:
    """Download and resumably extract the published Harbor task shards."""
    tree = destination / "tasks"
    receipt = destination / "complete.json"
    if receipt.is_file() and tree.is_dir():
        return PreparationReport(tree=tree, tasks=_read_receipt(receipt))

    if _task_count(tree) == EXPECTED_TASKS:
        _write_receipt(receipt, EXPECTED_TASKS)
        return PreparationReport(tree=tree, tasks=EXPECTED_TASKS)

    shards = _download_manifest(destination)
    for shard in shards:
        _prepare_shard(destination, shard)

    tasks = _task_count(tree)
    if tasks != EXPECTED_TASKS:
        raise ValueError(f"RST extraction produced {tasks} tasks, expected {EXPECTED_TASKS}")
    _write_receipt(receipt, tasks)
    return PreparationReport(tree=tree, tasks=tasks)


def prepared_tree(destination: Path) -> Path | None:
    """Return a completed tree without triggering downloads or a directory walk."""
    receipt = destination / "complete.json"
    tree = destination / "tasks"
    return tree if receipt.is_file() and tree.is_dir() else None


def _download_manifest(destination: Path) -> list[dict]:
    manifest = _download(destination, "metadata/shard_manifest.jsonl")
    return [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]


def _prepare_shard(destination: Path, shard: dict) -> None:
    name = Path(shard["shard"]).name
    receipt = destination / "receipts" / f"{name}.json"
    if receipt.is_file():
        return
    archive = _download(destination, shard["shard"])
    digest = _sha256(archive)
    if digest != shard["sha256"]:
        raise ValueError(f"checksum mismatch for {name}: {digest}")
    with tarfile.open(archive) as bundle:
        bundle.extractall(destination, filter="data")
    _write_json(receipt, {"sha256": digest, "tasks": shard["task_count"]})


def _download(destination: Path, filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            DATASET,
            filename,
            repo_type="dataset",
            revision=REVISION,
            local_dir=destination / "download",
        )
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _task_count(tree: Path) -> int:
    return sum(1 for _ in tree.glob("*/task.toml")) if tree.is_dir() else 0


def _read_receipt(path: Path) -> int:
    tasks = int(json.loads(path.read_text())["tasks"])
    if tasks != EXPECTED_TASKS:
        raise ValueError(f"RST receipt records {tasks} tasks, expected {EXPECTED_TASKS}")
    return tasks


def _write_receipt(path: Path, tasks: int) -> None:
    _write_json(path, {"dataset": DATASET, "revision": REVISION, "tasks": tasks})


def _write_json(path: Path, value: dict) -> None:
    """Publish a receipt only after its complete contents reach the filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(value) + "\n")
    temporary.replace(path)
