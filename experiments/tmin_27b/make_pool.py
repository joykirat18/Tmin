"""Rank the Qwen3.6-27B ZPD screen's confirmed tasks into a streaming_pool training pool.

    python experiments/tmin_27b/make_pool.py

The 4B combined pool's rule, applied to the 27B screen (zpd_screen_27b):

- **Kept:** 8 scored rollouts with 2-6 passes, not in the screen's runtime exclusions, and no
  disk-guard removal (merge_pool.py's ``confirmed``).
- **Dropped:** the 40 speech-to-text tasks in manifests/excluded-speech.json (each visit filled
  ~170 GB of the host's Docker disk).
- **Order:** round-robin across the task_complexity x domain cells, the screen's seeded order kept
  within a cell, so every prefix is balanced (merge_pool.py's ``round_robin``).
- **Sampler:** the 4B pool's ``order.sampler`` unchanged (the streaming_pool settings and seed),
  so only the model and the tasks differ from the 790-task run.

Writes pool/tmax_v11_27b_pool.json.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
SCREEN = EXPERIMENTS / "zpd_screen_27b"
MERGE = EXPERIMENTS / "zpd_screen_4b"
POOL_4B = EXPERIMENTS / "tmin_4b/pool/tmax_v11_4b_pool_combined.json"
OUT = HERE / "pool/tmax_v11_27b_pool.json"
SPEECH = HERE / "manifests/excluded-speech.json"
MODEL = {"name": "Qwen/Qwen3.6-27B", "revision": "8f33b98937c6031bb49e713dee3e8e185aafd26f"}
SOURCE = "zpd_screen_27b (kept 2/8-6/8)"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def screen_rows(summarize) -> list[dict]:
    collections = [summarize.OUTPUT / "collections" / s for s in summarize.SHARDS]
    return [summarize.row(t, c) for t, c in summarize.tasks(collections).items()]


def build() -> dict:
    # merge_pool imports `summarize` by name: load the 27B screen's copy under that name first,
    # so its WORKSPACE/OUTPUT point at the 27B collections.
    summarize = load("summarize", SCREEN / "summarize.py")
    merge = load("merge_pool_4b", MERGE / "merge_pool.py")
    skip = set(json.loads((SCREEN / "manifests/excluded-runtime.json").read_text())["tasks"])
    # Speech-to-text tasks: ~170 GB of sandbox disk per visit (manifests/excluded-speech.json).
    skip |= set(json.loads(SPEECH.read_text())["tasks"])
    rows = screen_rows(summarize)
    ours = {
        r["task"]: r
        for r in rows
        if r["scored"] >= 8
        and 2 <= r["passes"] <= 6
        and not r["disk_cap_removals"]
        and r["task"] not in skip
    }
    order = {
        t: i for i, t in enumerate(json.loads((SCREEN / "manifests/all.json").read_text())["tasks"])
    }
    meta = merge.metadata()
    entries = [
        dict(merge.entry(t, ours[t], meta, set()), source=SOURCE)
        for t in sorted(ours, key=order.__getitem__)
    ]
    for e in entries:
        e.pop("in_unhardened_pool")
    tasks = merge.round_robin(entries)
    for rank, t in enumerate(tasks, 1):
        t["rank"] = rank
    base = json.loads(POOL_4B.read_text())
    sampler_order = dict(base["order"], model=MODEL["name"])
    return {
        "name": "tmax-v1.1-qwen36-27b-zpd-pool",
        "version": 1,
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "description": (
            f"{len(tasks)} TMax v1.1 tasks that untrained Qwen3.6-27B passed 2-6 times in 8 in "
            "zpd_screen_27b, ranked round-robin across task_complexity x domain."
        ),
        "model": MODEL,
        "dataset": base["dataset"],
        "order": sampler_order,
        "summary": merge.summary([dict(t, in_unhardened_pool=False) for t in tasks]),
        "build": {
            "screen_rows": len(rows),
            "confirmed": len(ours),
            "git_commit": subprocess.check_output(
                ["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True
            ).strip(),
        },
        "tasks": tasks,
    }


def main() -> None:
    pool = build()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(pool, indent=1) + "\n")
    s = pool["summary"]
    print(f"{s['tasks']} tasks -> {OUT}")
    print("by complexity:", s["by_task_complexity"])
    print("by domain:", s["by_domain"])
    print("median screen pass rate:", s["median_screen_pass_rate"])


if __name__ == "__main__":
    main()
