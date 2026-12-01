"""Per-task pass counts from the screen's collections, the stage-2 list, and the ZPD pool.

    python summarize.py [--write]

Reads every saved cell in ``collections/shard-{a,b}`` straight from its JSON (no verifiers
import, so it runs anywhere). A cell is:

- **scored** when its episode completed with a solved score (0 or 1);
- an **error** otherwise. Errors are not counted as fails; they are reported separately, as in
  training, where an errored rollout is dropped.

With ``--write`` it writes ``workspace/.../analysis/``:

- ``tasks.jsonl``: one row per task with scored/passes/errors, median elapsed seconds and
  termination reasons;
- ``stage2.json``: tasks with 4 scored cells and 1-3 passes, for repeats = 8;
- ``zpd.json``: tasks with 8 scored cells and 2-6 passes (pass rate in [0.2, 0.8]).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

WORKSPACE = Path(
    os.environ.get("TARL_WORKSPACE", Path(__file__).resolve().parents[2] / "workspace")
)
OUTPUT = WORKSPACE / "experiments" / Path(__file__).resolve().parent.name
SHARDS = tuple(os.environ.get("ZPD_SHARDS", "zpd-a,zpd-b").split(","))


def cell(path: Path) -> tuple[str, dict]:
    record = json.loads(path.read_text())
    task, _repeat = (
        json.loads(record["request_id"])
        if isinstance(record["request_id"], str)
        else record["request_id"]
    )
    value = record.get("value") or {}
    traces = value.get("traces") or []
    score = None
    info: dict = {}
    if value.get("ok") and len(traces) == 1 and traces[0].get("ok"):
        score = traces[0].get("rewards", {}).get("solved", {}).get("score")
        info = traces[0].get("info", {}).get("vanillux_v2", {})
    errors = json.dumps(value.get("errors") or [t.get("errors") for t in traces])
    return task, {
        "score": score,
        # The broker hosts' 40 GB per-sandbox cap removes the container mid-rollout.
        "removed": "runtime container is missing" in errors,
        "elapsed": record.get("elapsed_sec"),
        "termination": info.get("termination_reason") if score is not None else "error",
    }


def tasks(collections: list[Path]) -> dict[str, list[dict]]:
    by_task: dict[str, list[dict]] = defaultdict(list)
    for collection in collections:
        for path in sorted((collection / "results").glob("*.json")):
            task, result = cell(path)
            by_task[task].append(result)
    return by_task


def row(task: str, cells: list[dict]) -> dict:
    scored = [c for c in cells if c["score"] is not None]
    elapsed = [c["elapsed"] for c in scored if c["elapsed"] is not None]
    return {
        "task": task,
        "scored": len(scored),
        "passes": sum(c["score"] > 0 for c in scored),
        "errors": len(cells) - len(scored),
        "median_elapsed_sec": statistics.median(elapsed) if elapsed else None,
        "terminations": dict(Counter(c["termination"] for c in cells)),
        "disk_cap_removals": sum(c["removed"] for c in cells),
    }


def report(rows: list[dict]) -> str:
    cells = sum(r["scored"] + r["errors"] for r in rows)
    errors = sum(r["errors"] for r in rows)
    four = [r for r in rows if r["scored"] >= 4]
    by_passes = Counter(min(r["passes"], 4) for r in four if r["scored"] == 4)
    ends = Counter()
    for r in rows:
        ends.update(r["terminations"])
    lines = [
        f"tasks touched {len(rows)}, cells {cells}, errors {errors} ({errors / max(cells, 1):.1%})",
        f"tasks with 4 scored: {len(four)}; passes of 4: "
        + ", ".join(f"{k}:{by_passes[k]}" for k in range(5)),
        "endings: " + ", ".join(f"{k} {v}" for k, v in ends.most_common()),
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = [
        row(t, c) for t, c in sorted(tasks([OUTPUT / "collections" / s for s in SHARDS]).items())
    ]
    print(report(rows))
    if not args.write:
        return
    out = OUTPUT / "analysis"
    out.mkdir(exist_ok=True)
    (out / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    stage2 = [r["task"] for r in rows if r["scored"] == 4 and 1 <= r["passes"] <= 3]
    zpd = [r["task"] for r in rows if r["scored"] >= 8 and 2 <= r["passes"] <= 6]
    fillers = [r["task"] for r in rows if r["disk_cap_removals"]]
    (out / "disk_fillers.json").write_text(json.dumps({"tasks": fillers}, indent=2) + "\n")
    (out / "stage2.json").write_text(json.dumps({"tasks": stage2}, indent=2) + "\n")
    (out / "zpd.json").write_text(json.dumps({"tasks": zpd}, indent=2) + "\n")
    print(f"stage2 {len(stage2)}, zpd {len(zpd)} -> {out}")


if __name__ == "__main__":
    main()
