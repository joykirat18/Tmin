"""Per-update wall-clock, rollouts and tokens of the 790-pool run and the one-pass run.

    python experiments/eval_terminalbench/run_costs.py

Reads prime-rl's file monitor (monitors/file/metrics.jsonl: time/step, progress/rollouts,
progress/tasks, progress/tokens per update) and writes analysis/run_costs.csv, one row per run and
update, plus a summary to stdout. The cost table and the score-against-compute figure read it.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

WORKSPACE = Path(
    os.environ.get("TARL_WORKSPACE", Path(__file__).resolve().parents[2] / "workspace")
)
POOL = WORKSPACE / "experiments/tmin_4b/runs"
ONEPASS = WORKSPACE / "experiments/one_pass_and_pool_size/n6837v11onepassll/runs"
OUT = WORKSPACE / "experiments/eval_terminalbench/analysis/run_costs.csv"
# series -> [(run directory, updates it contributes)], later resumes after earlier ones.
# These are the paper runs' directory names; substitute your own runs' ids to reproduce.
RUNS = {
    "pool790": [
        (POOL / "r0001_20261105T030743Z_fc3b1d8", range(1, 21)),
        (POOL / "r0001_20261105T151508Z_fc3b1d8", range(21, 101)),
        (POOL / "r0001_20261109T075708Z_fc3b1d8", range(101, 111)),
        (POOL / "r0001_20261110T024936Z_fc3b1d8", range(111, 141)),
        (POOL / "r0001_20261111T180859Z_fc3b1d8", range(141, 161)),
        (POOL / "r0001_20261113T082950Z_fc3b1d8", range(161, 201)),
    ],
    "onepass": [(ONEPASS / "r0001_20261111T070759Z_17da0cb", range(1, 101))],
}
FIELDS = ("time/step", "progress/rollouts", "progress/tasks", "progress/tokens")


def per_update(run: Path) -> dict[int, dict]:
    metrics = next(run.glob("output/*/monitors/file/metrics.jsonl"), None)
    out: dict[int, dict] = {}
    if metrics is None:
        return out
    for line in metrics.read_text().splitlines():
        row = json.loads(line)
        step = row.get("step")
        if step is None:
            continue
        rec = out.setdefault(int(step), {})
        rec.update({k: row[k] for k in FIELDS if k in row})
    return out


def rows() -> list[dict]:
    table = []
    for series, parts in RUNS.items():
        for run, updates in parts:
            per = per_update(run)
            for u in updates:
                rec = per.get(u, {})
                if "progress/rollouts" in rec:
                    table.append(
                        {
                            "series": series,
                            "update": u,
                            **{k.split("/")[1]: rec.get(k) for k in FIELDS},
                        }
                    )
    return table


def summary(series: str, mine: list[dict]) -> None:
    """Totals for the first 100, 140 and 200 updates of one series, where it has them."""
    for upto in (100, 140, 200):
        sub = [r for r in mine if r["update"] <= upto]
        if not sub or max(r["update"] for r in sub) < upto:
            continue
        hours = sum(r["step"] or 0 for r in sub) / 3600
        rollouts = sum(r["rollouts"] for r in sub)
        tasks = sum(r["tasks"] for r in sub)
        tokens = sum(r["tokens"] or 0 for r in sub) / 1e9
        print(
            f"{series} 1-{upto}: {hours:.1f} h wall-clock (sum of time/step), {rollouts:,} rollouts, "
            f"{tasks:,} tasks drawn, {tokens:.2f} B tokens"
        )
    if mine:
        print(f"{series}: {len(mine)} updates logged (last {max(r['update'] for r in mine)})")


def main() -> None:
    table = rows()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["series", "update", "step", "rollouts", "tasks", "tokens"]
        )
        writer.writeheader()
        writer.writerows(table)
    for series in RUNS:
        summary(series, [r for r in table if r["series"] == series])
    print(OUT)


if __name__ == "__main__":
    main()
