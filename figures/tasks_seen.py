"""Unique tasks each pool-size run trained on by step 100, from its orchestrator checkpoint.

    <prime-rl venv>/bin/python experiments/eval_terminalbench/tasks_seen.py

The streaming pool's state in `checkpoints/step_100/orchestrator/progress.pt` holds a record for every
task that has had at least one rollout group, plus the active set, the retired set and the reserve
(never drawn). "Seen" is a task with a record: the model generated rollouts on it. With 100 updates
of 8 live groups, the 64-task active set only turns over about 200 tasks, so pools above that are
mostly never reached, so the figures plot against tasks seen rather than pool size.

Writes workspace/experiments/eval_terminalbench/analysis/tasks_seen.csv.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import torch

WORKSPACE = Path(
    os.environ.get("TARL_WORKSPACE", Path(__file__).resolve().parents[1] / "workspace")
)
SCALING = WORKSPACE / "experiments/one_pass_and_pool_size"
POOL_RUN = WORKSPACE / "experiments/tmin_4b/runs/r0001_20261105T151508Z_fc3b1d8"
# The paper runs' directory names; substitute your own runs' ids to reproduce.
RUNS = {
    10: SCALING / "n10v11ll/runs/r0001_20261109T001345Z_17da0cb",
    25: SCALING / "n25v11ll/runs/r0001_20261106T161313Z_17da0cb",
    50: SCALING / "n50v11/runs/r0001_20261104T224619Z_bd79f68",
    100: SCALING / "n100v11/runs/r0001_20261104T221841Z_bd79f68",
    200: SCALING / "n200v11/runs/r0001_20261107T121656Z_dcbf636",
    400: SCALING / "n400v11ll/runs/r0001_20261109T150339Z_17da0cb",
    790: POOL_RUN,
}
OUT = WORKSPACE / "experiments/eval_terminalbench/analysis/tasks_seen.csv"


def counts(run: Path) -> dict:
    ckpt = next(run.glob("output/*/checkpoints/step_100/orchestrator/progress.pt"))
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    sampler = next(iter(state["train_source"]["envs"].values()))["sampler"]
    progress = state["progress"]
    return {
        "seen": len(sampler["records"]),
        "drawn": len(sampler["active"]) + len(sampler["retired"]),
        "never_drawn": len(sampler["reserve"]),
        "groups": progress.total_problems,
        "rollouts": progress.total_samples,
    }


def main() -> None:
    rows = [{"N": n, "run": run.name, **counts(run)} for n, run in RUNS.items()]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print(OUT)


if __name__ == "__main__":
    main()
