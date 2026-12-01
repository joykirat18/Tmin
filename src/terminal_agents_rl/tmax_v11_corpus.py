"""TMax v1.1 as a Harbor task tree the training taskset loads.

TMax v1.1 (``TMaxxx/tmax-13k-v1.1-harbor``) keeps 13,565 of TMax's 14,601 tasks with the same
task IDs and instructions. It rewrote most verifiers, inlined them into ``tests/test.sh``, and
gave every environment a short Dockerfile on top of the task's prebuilt image on Docker Hub.
Unlike v1.0 it ships as Harbor tasks, so nothing has to be generated, but two fields of every
``task.toml`` need rewriting before verifiers' Harbor parser accepts it:

- ``[agent].user`` and ``[verifier].user`` are ``"root"`` on every task, and verifiers refuses
  any verifier user. The Dockerfile already ends in ``USER root``, so the sandbox runs every
  command as root without them. A user other than root is refused here rather than dropped,
  because dropping it would change who runs the task.
- ``[task]`` names the task ``"tmax/<task id>-v1.1"``. The curriculum keys tasks by name, and
  every trace reader in this repository matches the bare task ID. Harbor accepts only an
  ``org/name`` there, and names a task without a ``[task]`` table by its directory, as in the
  v1.0 tree, so the table is dropped. Its one other field, ``description``, repeats
  ``[metadata].scenario``.

``setup.sh`` at each task's root is the original build recipe, kept by the publishers for
provenance. The image already contains its result, and their README says not to rerun it.
"""

from __future__ import annotations

import json
import tomllib
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

DATASET = "TMaxxx/tmax-13k-v1.1-harbor"
REVISION = "5305c26042bf4c312fe24cb1b6e3191a0057040a"
EXPECTED_TASKS = 13_565
ROOT_USER = 'user = "root"'


def prepare(destination: Path) -> Path:
    """Download the published archive and extract it, rewritten, into ``destination/tasks``."""
    from huggingface_hub import hf_hub_download

    tree = destination / "tasks"
    archive = hf_hub_download(DATASET, "tasks.zip", repo_type="dataset", revision=REVISION)
    extract(Path(archive), tree)
    count = sum(1 for _ in tree.glob("*/task.toml"))
    if count != EXPECTED_TASKS:
        raise ValueError(f"TMax v1.1 extraction produced {count} tasks, expected {EXPECTED_TASKS}")
    receipt = {"dataset": DATASET, "revision": REVISION, "tasks": count}
    (destination / "complete.json").write_text(json.dumps(receipt, indent=1))
    return tree


def prepared_tree(destination: Path) -> Path | None:
    """The finished tree, without downloading or walking it."""
    tree = destination / "tasks"
    return tree if (destination / "complete.json").is_file() and tree.is_dir() else None


def extract(archive: Path, tree: Path) -> None:
    """Write every task in *archive* under *tree*, ``task.toml`` last so a rerun resumes."""
    with zipfile.ZipFile(archive) as bundle:
        by_task: dict[str, list[zipfile.ZipInfo]] = defaultdict(list)
        for info in bundle.infolist():
            if not info.is_dir():
                by_task[_task_of(info.filename)].append(info)
        for task, members in by_task.items():
            if not (tree / task / "task.toml").is_file():
                _extract_task(bundle, task, members, tree / task)


def _task_of(member: str) -> str:
    parts = PurePosixPath(member).parts
    if len(parts) < 2 or any(part in ("..", "") for part in parts) or member.startswith("/"):
        raise ValueError(f"unexpected archive member {member!r}")
    return parts[0]


def _extract_task(bundle: zipfile.ZipFile, task: str, members, out: Path) -> None:
    config = None
    for info in members:
        relative = PurePosixPath(info.filename).relative_to(task)
        if str(relative) == "task.toml":
            config = bundle.read(info).decode()
            continue
        path = out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bundle.read(info))
        if mode := (info.external_attr >> 16) & 0o777:
            path.chmod(mode)
    if config is None:
        raise ValueError(f"{task} has no task.toml")
    (out / "task.toml").write_text(loadable_config(config, task))


def loadable_config(text: str, task_id: str) -> str:
    """*text* without its root user declarations or its ``[task]`` table."""
    lines, section = [], None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            section = stripped
        if not _dropped(section, stripped):
            lines.append(line)
    rewritten = "\n".join(lines) + "\n"
    parsed = tomllib.loads(rewritten)
    for table in ("agent", "verifier"):
        if "user" in parsed.get(table, {}):
            raise ValueError(f"{task_id}: [{table}].user is {parsed[table]['user']!r}, not root")
    return rewritten


def _dropped(section: str | None, line: str) -> bool:
    return section == "[task]" or (section in ("[agent]", "[verifier]") and line == ROOT_USER)
