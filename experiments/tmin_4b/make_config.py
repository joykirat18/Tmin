"""Render the run config: the pool-size scaling recipe on the combined TMax v1.1 4B pool.

    python experiments/tmin_4b/make_config.py               # rl.toml and tasks.txt

Tasks are ``pool/tmax_v11_4b_pool_combined.json``'s ``tasks[]`` in rank order, minus the ones
whose hardened image is an Apptainer SIF conversion. Docker cannot load those on the broker hosts
(see zpd_screen_4b/manifests/excluded-sif.json), so every rollout would
fail to build and the task would hold a pool slot forever. The sampler is the pool's own
``order.sampler`` (streaming_pool settings and seed). ``tasks.txt`` lists the training tasks,
one per line.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
POOL = HERE / "pool/tmax_v11_4b_pool_combined.json"
SIF = ROOT / "experiments/zpd_screen_4b/manifests/excluded-sif.json"
TEMPLATE = HERE / "rl.template.toml"
# The converted v1.1 task tree (zpd_screen_4b/convert.py), relative to third_party/prime-rl where
# prime-rl runs the orchestrator, i.e. <repo>/workspace/corpora/tmax-13k-v1.1/tarl-tasks.
TASKS_DIR = "../../workspace/corpora/tmax-13k-v1.1/tarl-tasks"
OUT = "rl.toml"


def training_tasks(pool: dict, sif: set[str], replace: dict[str, str] | None = None) -> list[str]:
    """The pool's task_ids in rank order, without the SIF-image tasks, with ``replace``
    substitutions made in place (same rank)."""
    replace = replace or {}
    ranked = sorted(pool["tasks"], key=lambda t: t["rank"])
    tasks = [replace.get(t["task_id"], t["task_id"]) for t in ranked if t["task_id"] not in sif]
    if len(tasks) != len(set(tasks)):
        raise ValueError("a replacement is already in the training list")
    return tasks


def replacements() -> dict[str, str]:
    """replacements.json's substitutions: pool task -> the task that trains in its place."""
    path = HERE / "replacements.json"
    if not path.exists():
        return {}
    return {old: r["with"] for old, r in json.loads(path.read_text())["replace"].items()}


def render(pool: dict, tasks: list[str], template: str, tasks_dir: str = TASKS_DIR) -> str:
    sampler = pool["order"]["sampler"]
    listing = "[\n" + "".join(f'    "{task}",\n' for task in tasks) + "]"
    return template.format(
        tasks=listing,
        n=len(tasks),
        tasks_dir=tasks_dir,
        active=sampler["active"],
        graduate_above=sampler["graduate_above"],
        retire_below=sampler["retire_below"],
        min_trials=sampler["min_trials"],
        max_trials=sampler["max_trials"],
        decay=sampler["decay"],
        seed=sampler["seed"],
    )


def main() -> None:
    pool = json.loads(POOL.read_text())
    sif = set(json.loads(SIF.read_text())["tasks"])
    tasks = training_tasks(pool, sif, replacements())
    text = render(pool, tasks, TEMPLATE.read_text())
    (HERE / OUT).write_text(text)
    (HERE / "tasks.txt").write_text("".join(f"{t}\n" for t in tasks))
    left_out = [t["task_id"] for t in pool["tasks"] if t["task_id"] in sif]
    print(
        f"{OUT}: {len(tasks)} of {len(pool['tasks'])} pool tasks; SIF left out: {left_out}; "
        f"replaced: {replacements()}"
    )


if __name__ == "__main__":
    main()
