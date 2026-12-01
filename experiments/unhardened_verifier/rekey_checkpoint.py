"""Rekey a checkpoint's task pool by task name, in place.

    python experiments/unhardened_verifier/rekey_checkpoint.py \\
        <checkpoint>/step_N <old checkout>

Checkpoints written by an earlier version of the pool sampler key the streaming pool by verifiers' default
task key: a hash of the whole task record, including the absolute ``task_dir``
and image path of the checkout the run was launched from. This rebuilds each
hash as that checkout computed it, maps it to the task's name, and rewrites
``orchestrator/progress.pt`` under the new keys. The original is kept beside
it as ``progress.hash-keys.pt``. The trainer state is not touched.

Run it in prime-rl's environment from the repository root.
"""

from __future__ import annotations

import argparse
import shutil
import tomllib
from pathlib import Path

import torch

EXPERIMENT = Path(__file__).parent
REPO = EXPERIMENT.parent.parent
IMAGE_PREFIX = "broker-context:"


def run_tasks():
    """The run's tasks, loaded by the current code."""
    from terminal_agents_rl.verifiers_taskset_v2 import taskset_class

    config = tomllib.loads((EXPERIMENT / "rl.toml").read_text())
    taskset = config["orchestrator"]["train"]["source"][0]["env"]["taskset"]
    cls = taskset_class()
    return list(cls(cls.Config(suite=taskset["suite"], tasks=taskset["tasks"])).load())


def moved(path: str, old_checkout: Path) -> str:
    """*path*, as it was spelled under *old_checkout*."""
    relative = Path(path)
    if relative.is_absolute():
        relative = relative.relative_to(REPO)
    return str(old_checkout / relative)


def old_key(task, old_checkout: Path) -> str:
    from verifiers.v1.task import task_key

    data = task.data.model_dump(mode="json", exclude_none=True)
    data["task_dir"] = moved(data["task_dir"], old_checkout)
    data["image"] = IMAGE_PREFIX + moved(data["image"].removeprefix(IMAGE_PREFIX), old_checkout)
    return task_key(data)


def rekey(sampler: dict, names: dict[str, str]) -> dict:
    saved = {*sampler["active"], *sampler["reserve"], *sampler["retired"], *sampler["records"]}
    unknown = saved - names.keys()
    if unknown:
        raise SystemExit(f"{len(unknown)} of {len(saved)} saved keys match no task")
    return {
        "rng": sampler["rng"],
        "active": [names[key] for key in sampler["active"]],
        "reserve": [names[key] for key in sampler["reserve"]],
        "retired": {names[key]: reason for key, reason in sampler["retired"].items()},
        "records": {names[key]: record for key, record in sampler["records"].items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("old_checkout", type=Path)
    args = parser.parse_args()
    progress_file = args.checkpoint / "orchestrator" / "progress.pt"
    backup = progress_file.with_name("progress.hash-keys.pt")
    if backup.exists():
        raise SystemExit(f"{backup} exists; this checkpoint is already rekeyed")

    names = {old_key(task, args.old_checkout): task.data.name for task in run_tasks()}
    progress = torch.load(progress_file, weights_only=False)
    for env in progress["train_source"]["envs"].values():
        env["sampler"] = rekey(env["sampler"], names)

    # Written beside the original and swapped in by rename, so an interruption
    # leaves either the old file or the new one, never half of one.
    rekeyed = progress_file.with_name("progress.pt.partial")
    torch.save(progress, rekeyed)
    shutil.copy2(progress_file, backup)
    rekeyed.replace(progress_file)
    print(f"rekeyed {progress_file}; original kept as {backup.name}")


if __name__ == "__main__":
    main()
