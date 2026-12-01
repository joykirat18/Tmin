"""Make TMax 13K v1.1's Harbor tasks loadable by our taskset, and write the screen manifests.

    python experiments/zpd_screen_4b/convert.py

Reads the extracted Harbor release (``TMaxxx/tmax-13k-v1.1-harbor``) and the metadata table
(``TMaxxx/tmax-13k-v1.1-metadata``) from ``workspace/corpora/tmax-13k-v1.1/`` and writes
``workspace/corpora/tmax-13k-v1.1/tarl-tasks/<task_id>/``. Each task is copied unchanged
except for two things our loader cannot take:

- ``user = "root"`` under ``[agent]`` and ``[verifier]``. verifiers refuses ``[verifier].user``;
  both already run as root, so dropping the key changes nothing.
- ``environment/docker-compose.yaml``, which only pins ``platform: linux/amd64``. Our broker
  builds the Dockerfile directly, and every broker host is amd64.

The Dockerfile (``FROM`` the task's published image, whose setup is already baked in),
instruction, verifier and ``setup.sh`` are copied byte for byte.

The screen covers the tasks TMax's strong-model check solved at least once
(``validation_status == "validated"``, 7,015), in a seeded random order, dealt alternately into
two shards: one shard per broker host. It leaves out the 155 of those whose hardened image is
an Apptainer SIF conversion (``kind == "sif"`` in ``image-manifest.jsonl``). Docker cannot load
those images on our broker hosts ("failed to register layer: lsetxattr
/.singularity.d/actions/exec: xattr security.selinux"), so they could not be trained on here
either. They are listed in ``manifests/excluded-sif.json``. Excluding after dealing keeps every
other task in the shard and position it had.

    python convert.py --manifests-only     # rewrite the manifests, skip the task copy
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import tomllib
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
WORKSPACE = Path(
    os.environ.get("TARL_WORKSPACE", Path(__file__).resolve().parents[2] / "workspace")
)
CORPUS = WORKSPACE / "corpora/tmax-13k-v1.1"
SOURCE = CORPUS / "harbor/tasks"
METADATA = CORPUS / "metadata/data/train-00000-of-00001.parquet"
IMAGES = CORPUS / "image-manifest.jsonl"
OUT = CORPUS / "tarl-tasks"
SEED = 20261103
REVISIONS = {
    "TMaxxx/tmax-13k-v1.1": "777fb9a935cc45caa25b0c69cda820d581a472bd",
    "TMaxxx/tmax-13k-v1.1-harbor": "5305c26042bf4c312fe24cb1b6e3191a0057040a",
    "TMaxxx/tmax-13k-v1.1-metadata": "bd6aa1e576948162025249e9bcd0401a73573f98",
}
USER_LINE = re.compile(r'^user = "root"\n', re.MULTILINE)


def convert_toml(text: str) -> str:
    """The task.toml without its ``user = "root"`` lines, otherwise identical."""
    converted = USER_LINE.sub("", text)
    before, after = tomllib.loads(text), tomllib.loads(converted)
    for section in ("agent", "verifier"):
        before.get(section, {}).pop("user", None)
    if before != after:
        raise ValueError("removing user lines changed more than the user keys")
    if "user" in str(after.get("agent", {})) or "user" in after.get("verifier", {}):
        raise ValueError("a non-root user survived")
    return converted


def convert_task(source: Path, out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(
        source, out, symlinks=False, ignore=shutil.ignore_patterns("docker-compose.yaml")
    )
    toml = out / "task.toml"
    toml.write_text(convert_toml(toml.read_text()))


def validated_tasks(metadata: Path = METADATA) -> list[str]:
    table = pq.read_table(metadata, columns=["task_id", "validation_status", "in_filtered_subset"])
    rows = table.to_pylist()
    validated = sorted(r["task_id"] for r in rows if r["validation_status"] == "validated")
    if validated != sorted(r["task_id"] for r in rows if r["in_filtered_subset"]):
        raise ValueError("validated and in_filtered_subset disagree")
    return validated


def sif_tasks(images: Path = IMAGES) -> set[str]:
    """Tasks whose hardened image was converted from an Apptainer SIF."""
    rows = [json.loads(line) for line in images.read_text().splitlines() if line.strip()]
    return {row["task_id"] for row in rows if row["kind"] == "sif"}


def shards(tasks: list[str], seed: int = SEED) -> tuple[list[str], list[str]]:
    """A seeded random order, dealt alternately so both shards are random samples."""
    order = sorted(tasks)
    random.Random(f"tmax13k-v11-zpd-{seed}").shuffle(order)
    return order[0::2], order[1::2]


def write_manifest(path: Path, tasks: list[str], **extra: object) -> None:
    path.write_text(json.dumps({**extra, "tasks": tasks}, indent=2) + "\n")


def convert_all() -> list[str]:
    names = sorted(p.name for p in SOURCE.iterdir() if (p / "task.toml").is_file())
    OUT.mkdir(exist_ok=True)
    for i, name in enumerate(names):
        convert_task(SOURCE / name, OUT / name)
        if i % 1000 == 0:
            print(f"{i}/{len(names)}", flush=True)
    return names


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests-only", action="store_true")
    args = parser.parse_args()
    names = sorted(p.name for p in OUT.iterdir()) if args.manifests_only else convert_all()
    validated = validated_tasks()
    missing = set(validated) - set(names)
    if missing:
        raise ValueError(f"{len(missing)} validated tasks missing from the release")
    excluded = sif_tasks() & set(validated)
    a, b = ([t for t in shard if t not in excluded] for shard in shards(validated))
    (HERE / "manifests").mkdir(exist_ok=True)
    rule = "validation_status == validated, minus SIF-converted images (excluded-sif.json)"
    common = {"seed": SEED, "revisions": REVISIONS, "rule": rule}
    write_manifest(HERE / "manifests/excluded-sif.json", sorted(excluded), reason="sif image")
    write_manifest(HERE / "manifests/shard-a.json", a, shard="a", **common)
    write_manifest(HERE / "manifests/shard-b.json", b, shard="b", **common)
    write_manifest(HERE / "manifests/smoke-a.json", a[:2], shard="a", smoke=True)
    write_manifest(HERE / "manifests/smoke-b.json", b[:2], shard="b", smoke=True)
    print(f"{len(names)} tasks in {OUT}; excluded {len(excluded)}; shards {len(a)} + {len(b)}")


if __name__ == "__main__":
    main()
