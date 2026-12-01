"""Combine this screen's confirmed ZPD tasks with the existing TMax v1.1 4B pool.

    python merge_pool.py [--base PATH] [--out PATH]

The base pool (the 342 ranked tasks of the ``hardened_verifier`` screen, written by
``hardened_verifier/export_pool.py`` to ``$TARL_WORKSPACE/experiments/hardened_verifier/export/
tmax_v11_4b_pool.json``) is kept as is: same entries, same order, ranks 1-342. This
screen's confirmed tasks that are not already in it are appended after it, so a run that
reproduces the base pool's prefix is unchanged.

- **Appended tasks** have 2-6 passes out of 8 scored rollouts, and are neither dropped nor
  excluded mid-screen. Disk-fillers, tasks whose sandbox a host's disk guard removed, are left
  out even if their pass rate qualifies.
- **Their order** is round-robin across the task_complexity x domain cells, as in the base pool,
  so every prefix of the appended block is balanced. Within a cell, the screen's seeded order
  is kept.
- **Metadata** (task_complexity, domain, skill_type, primitive_skills) comes from
  TMaxxx/tmax-13k-v1.1-metadata at the base pool's pinned revision, joined on task_id.
  in_unhardened_pool is membership in the 611-task TMax v1.0 pool of TMin-4B-Unhardened-Verifier
  (unhardened_verifier_stage1/rl.toml).
- **``source``** on every entry says which screen kept it. The two screens' rules differ:
  the base keeps 1/8-6/8, this screen 2/8-6/8.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import summarize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = summarize.WORKSPACE / "experiments/hardened_verifier/export/tmax_v11_4b_pool.json"
CORPUS = summarize.WORKSPACE / "corpora/tmax-13k-v1.1"
METADATA = CORPUS / "metadata/data/train-00000-of-00001.parquet"
METADATA_REVISION = "bd6aa1e576948162025249e9bcd0401a73573f98"
V10_POOL_CONFIG = ROOT / "experiments/unhardened_verifier_stage1/rl.toml"
OUT = summarize.OUTPUT / "analysis/tmax_v11_4b_pool_combined.json"
BASE_SOURCE = "hardened_verifier screen (kept 1/8-6/8)"
OUR_SOURCE = "zpd_screen_4b (kept 2/8-6/8)"


def metadata() -> dict[str, dict]:
    columns = ["task_id", "task_complexity", "domain", "skill_type", "primitive_skills"]
    return {r["task_id"]: r for r in pq.read_table(METADATA, columns=columns).to_pylist()}


def unhardened_pool() -> set[str]:
    config = tomllib.loads(V10_POOL_CONFIG.read_text())
    return set(config["orchestrator"]["train"]["source"][0]["env"]["taskset"]["tasks"])


def screen_order() -> list[str]:
    order = []
    for shard in ("a", "b"):
        order += json.loads((HERE / f"manifests/shard-{shard}.json").read_text())["tasks"]
    return order


def excluded() -> set[str]:
    path = HERE / "manifests/excluded-runtime.json"
    return set(json.loads(path.read_text())["tasks"]) if path.exists() else set()


def confirmed(rows: list[dict]) -> dict[str, dict]:
    """Tasks this screen confirmed: 2-6 of 8 scored, not excluded, no disk-guard removal."""
    skip = excluded()
    return {
        r["task"]: r
        for r in rows
        if r["scored"] >= 8
        and 2 <= r["passes"] <= 6
        and not r["disk_cap_removals"]
        and r["task"] not in skip
    }


def skills(value: object) -> list[str]:
    """primitive_skills is a JSON-encoded list in the metadata table."""
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
        raise ValueError(f"unexpected primitive_skills: {value!r}")
    return parsed


def entry(task: str, row: dict, meta: dict, unhardened: set[str]) -> dict:
    m = meta[task]
    return {
        "rank": 0,
        "task_id": task,
        "task_complexity": m["task_complexity"].split()[0],
        "domain": m["domain"],
        "skill_type": m["skill_type"],
        "primitive_skills": skills(m["primitive_skills"]),
        "screen": {
            "rollouts": row["scored"],
            "passes": row["passes"],
            "pass_rate": round(row["passes"] / row["scored"], 4),
        },
        "in_unhardened_pool": task in unhardened,
        "source": OUR_SOURCE,
    }


def round_robin(entries: list[dict]) -> list[dict]:
    """Interleave task_complexity x domain cells so every prefix stays balanced."""
    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for e in entries:
        cells[(e["task_complexity"], e["domain"])].append(e)
    keys = sorted(cells)
    ordered = []
    while any(cells[k] for k in keys):
        ordered += [cells[k].pop(0) for k in keys if cells[k]]
    return ordered


def summary(tasks: list[dict]) -> dict:
    rates = sorted(t["screen"]["pass_rate"] for t in tasks)
    return {
        "tasks": len(tasks),
        "by_source": dict(Counter(t["source"] for t in tasks)),
        "by_task_complexity": dict(Counter(t["task_complexity"] for t in tasks).most_common()),
        "by_domain": dict(Counter(t["domain"] for t in tasks).most_common()),
        "median_screen_pass_rate": rates[len(rates) // 2] if rates else None,
        "from_unhardened_pool": sum(t["in_unhardened_pool"] for t in tasks),
    }


def check(base: dict, meta: dict) -> None:
    """The base pool's own metadata must match the table we join against."""
    mismatched = [
        t["task_id"]
        for t in base["tasks"]
        if meta[t["task_id"]]["domain"] != t["domain"]
        or meta[t["task_id"]]["task_complexity"].split()[0] != t["task_complexity"]
    ]
    if mismatched:
        raise ValueError(
            f"base pool metadata disagrees for {len(mismatched)} tasks: {mismatched[:3]}"
        )
    if base["dataset"]["metadata"]["revision"] != METADATA_REVISION:
        raise ValueError("base pool pins a different metadata revision")


def merge(base: dict, rows: list[dict]) -> dict:
    meta, unhardened = metadata(), unhardened_pool()
    check(base, meta)
    in_base = {t["task_id"] for t in base["tasks"]}
    ours = confirmed(rows)
    position = {t: i for i, t in enumerate(screen_order())}
    new = sorted((t for t in ours if t not in in_base), key=position.__getitem__)
    tasks = [dict(t, source=BASE_SOURCE) for t in base["tasks"]]
    tasks += round_robin([entry(t, ours[t], meta, unhardened) for t in new])
    for rank, t in enumerate(tasks, 1):
        t["rank"] = rank
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("combined pool repeats a task")
    combined = {k: v for k, v in base.items() if k != "tasks"}
    combined.update(
        name=f"{base['name']}+zpd-screen",
        created=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        description=(
            f"{len(tasks)} TMax v1.1 tasks: the {len(base['tasks'])} of {base['name']} (ranks "
            f"1-{len(base['tasks'])}, unchanged), then {len(new)} more that untrained "
            "Qwen3.5-4B passed 2-6 times in 8 in zpd_screen_4b."
        ),
        summary=summary(tasks),
        merge={
            "base": str(BASE),
            "base_tasks": len(base["tasks"]),
            "screen_confirmed": len(ours),
            "screen_confirmed_already_in_base": len(set(ours) & in_base),
            "appended": len(new),
            "appended_order": "round-robin across task_complexity x domain, as in the base",
            "git_commit": subprocess.check_output(
                ["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True
            ).strip(),
        },
        tasks=tasks,
    )
    combined["fields"] = dict(base["fields"], source="which screen kept the task, and its rule")
    return combined


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    rows = [
        summarize.row(t, c)
        for t, c in summarize.tasks(
            [summarize.OUTPUT / "collections" / s for s in summarize.SHARDS]
        ).items()
    ]
    combined = merge(json.loads(args.base.read_text()), rows)
    args.out.write_text(json.dumps(combined, indent=1) + "\n")
    m = combined["merge"]
    print(
        f"{combined['summary']['tasks']} tasks -> {args.out}: base {m['base_tasks']}, "
        f"screen confirmed {m['screen_confirmed']} ({m['screen_confirmed_already_in_base']} "
        f"already in base), appended {m['appended']}"
    )


if __name__ == "__main__":
    main()
