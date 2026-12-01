"""Make a resumable copy of a checkpoint with replacements.json's swaps applied to the pool state.

    python patch_resume.py CHECKPOINT_STEP_DIR RESUME_STEP_DIR

The streaming pool saves its active/reserve/retired task keys and per-task records in the
orchestrator checkpoint, and refuses to resume when a saved key is missing from the taskset. To
resume with a task swapped out, the copy renames each replaced key in place (same position in
active or reserve, same retirement reason) and drops its record, so the replacement starts fresh.

The copy hard-links every file except orchestrator/progress.pt, which is written as a new file;
the original checkpoint is left untouched.
"""

import json
import os
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PREFIX, SUFFIX = "tmax/", "-v1.1"
ENV = "tmax-v11"


def key(task_id: str) -> str:
    return f"{PREFIX}{task_id}{SUFFIX}"


def swap(pool: dict, old: str, new: str) -> str:
    if key(new) in {*pool["active"], *pool["reserve"], *pool["retired"]}:
        raise ValueError(f"{new} is already in the checkpointed pool")
    pool["records"].pop(key(old), None)
    for name in ("active", "reserve"):
        if key(old) in pool[name]:
            pool[name][pool[name].index(key(old))] = key(new)
            return name
    if key(old) in pool["retired"]:
        pool["retired"] = {
            (key(new) if k == key(old) else k): v for k, v in pool["retired"].items()
        }
        return "retired"
    raise ValueError(f"{old} is not in the checkpointed pool")


def main() -> None:
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    if target.exists():
        sys.exit(f"{target} exists")
    shutil.copytree(source, target, copy_function=os.link)
    progress = target / "orchestrator" / "progress.pt"
    state = torch.load(progress, weights_only=False)
    pool = state["train_source"]["envs"][ENV]["sampler"]
    before = len({*pool["active"], *pool["reserve"], *pool["retired"]})
    replace = json.loads((HERE / "replacements.json").read_text())["replace"]
    for old, entry in replace.items():
        if key(old) in {*pool["active"], *pool["reserve"], *pool["retired"]}:
            print(f"{old} -> {entry['with']} ({swap(pool, old, entry['with'])})")
    after = {*pool["active"], *pool["reserve"], *pool["retired"]}
    if len(after) != before:
        raise ValueError(f"pool size changed: {before} -> {len(after)}")
    # A new file, not a write through the hard link, so the original checkpoint keeps its state.
    progress.unlink()
    torch.save(state, progress)
    print(
        f"{target}: step {state['progress'].step}, pool {len(after)} tasks, active {len(pool['active'])}"
    )


if __name__ == "__main__":
    main()
