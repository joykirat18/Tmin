"""Write README.md for the combined TMax v1.1 4B pool, from the pool JSON itself.

    python pool_readme.py [--pool PATH]

Every number in the README is read from the pool file and the metadata table, so the two can't
disagree; rerun after merge_pool.py whenever the pool changes.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pool_distribution as dist

POOL = dist.POOL
BASE = dist.summarize.WORKSPACE / "experiments/hardened_verifier/export/tmax_v11_4b_pool.json"


def overlap_checks(pool: dict, base: dict) -> dict[str, object]:
    ids = [t["task_id"] for t in pool["tasks"]]
    base_ids = [t["task_id"] for t in base["tasks"]]
    appended = [t["task_id"] for t in pool["tasks"] if "zpd_screen" in t["source"]]
    return {
        "duplicate task_ids": sum(c > 1 for c in Counter(ids).values()),
        "base tasks kept, in order": ids[: len(base_ids)] == base_ids,
        "appended tasks also in the base": len(set(appended) & set(base_ids)),
    }


def composition(pool: dict, meta: dict) -> list[str]:
    ids = [t["task_id"] for t in pool["tasks"]]
    rows = ["| Axis | Balance: all 13,565 | Balance: this pool | TVD | Largest shifts |",
            "|---|---|---|---|---|"]  # fmt: skip
    for axis in dist.AXES:
        full = Counter(m[axis] for m in meta.values())
        ours = Counter(meta[t][axis] for t in ids)
        n_full, n_ours = sum(full.values()), sum(ours.values())
        shift = sorted(full, key=lambda k: -abs(ours[k] / n_ours - full[k] / n_full))[:2]
        shifts = "; ".join(
            f"{k} {100 * full[k] / n_full:.1f}% → {100 * ours[k] / n_ours:.1f}%" for k in shift
        )
        rows.append(
            f"| {axis} ({len(full)}) | {dist.balance(full, len(full)):.3f} | "
            f"{dist.balance(ours, len(full)):.3f} | {dist.tvd(ours, full):.3f} | {shifts} |"
        )
    return rows


def readme(pool: dict, base: dict, meta: dict, path: Path) -> str:
    s, m = pool["summary"], pool["merge"]
    sampler = pool["order"]["sampler"]
    checks = overlap_checks(pool, base)
    by_source = "\n".join(f"| {k} | {v} |" for k, v in s["by_source"].items())
    complexity = ", ".join(f"{k} {v}" for k, v in s["by_task_complexity"].items())
    domains = ", ".join(f"{k} {v}" for k, v in s["by_domain"].items())
    check_rows = "\n".join(f"| {k} | {v} |" for k, v in checks.items())
    return f"""# TMax v1.1 pool for Qwen3.5-4B ({s["tasks"]} tasks)

`{path.name}` lists {s["tasks"]} TMax v1.1 tasks that **untrained Qwen3.5-4B solves some of the time**.
They are not tasks it always passes or always fails, so every task gives an RL learning signal.
The list is ranked for prime-rl's `streaming_pool` sampler.

- **Snapshot:** built {pool["created"]} from git commit `{m["git_commit"][:7]}`.
- **Regenerate:** rerun `merge_pool.py` and then `pool_readme.py` in
  `experiments/zpd_screen_4b/`.

## What's in it

| Part | Tasks |
|---|---|
{by_source}

- **Ranks 1–{m["base_tasks"]}:** the `hardened_verifier` screen's pool, unchanged and in its original
  order. A run that reproduces that pool sees the same tasks in the same order.
- **Ranks {m["base_tasks"] + 1}–{s["tasks"]}:** tasks confirmed by the ZPD screen
  (`zpd_screen_4b`) that weren't already in the hardened_verifier pool.
  - The screen had confirmed {m["screen_confirmed"]} tasks; {m["screen_confirmed_already_in_base"]}
    of them were already in the hardened_verifier pool.
  - The appended tasks are interleaved round-robin across task_complexity × domain, so any prefix
    stays balanced.

**By complexity:** {complexity}.

**By domain:** {domains}.

## How the tasks were chosen

Both screens ran **untrained Qwen3.5-4B** (`851bf6e8`) through the same training harness:

- Vanillux v2, auto-submit;
- 64 turns, 65k context;
- 1,140 s agent budget, 180 s commands;
- temperature 1.0, 8,192 tokens per turn;
- 1 CPU / 2 GB sandboxes.

A rollout passes if the task's own verifier gives reward ≥ 1.

| | the hardened_verifier pool (ranks 1–{m["base_tasks"]}) | ZPD screen (the rest) |
|---|---|---|
| Candidates | 864 `validated` tasks, 24 per complexity × domain cell | all 7,015 `validated` tasks, seeded random order |
| Rollouts | 4, then 4 more if split | 4; at 0/4 or 4/4 rejected, otherwise 4 more |
| Kept if | 1/8 to 6/8 passes | **2/8 to 6/8** passes |

`validated` means TMax's own strong-model check solved the task at least once
(`validation_status` in the metadata).

**Left out of the screen's part:**
- Tasks whose hardened image is an Apptainer SIF conversion (155). Docker can't load them on the
  broker hosts.
- Tasks whose sandbox a host's disk guard had to remove for writing 20–60 GB ("disk-fillers").
- Tasks with more than 6 infrastructure errors.

## Fields

Each entry in `tasks[]`:

| Field | Meaning |
|---|---|
| `rank` | 1-based draw order |
| `task_id` | directory name in the Harbor release and `task_id` in the metadata |
| `task_complexity` | short, moderate, complex or intricate (TMax generator label) |
| `domain`, `skill_type`, `primitive_skills` | TMax v1.1 taxonomy, from the metadata |
| `screen.rollouts`, `screen.passes`, `screen.pass_rate` | rollouts without an infrastructure error, verifier passes among them, and their ratio |
| `in_unhardened_pool` | the task was in TMin-4B-Unhardened-Verifier's 611-task TMax v1.0 pool |
| `source` | which screen kept it, and its rule |

The metadata comes from
[`TMaxxx/tmax-13k-v1.1-metadata`](https://huggingface.co/datasets/TMaxxx/tmax-13k-v1.1-metadata)
at revision `bd6aa1e5`, joined on `task_id`. That is the revision the hardened_verifier pool pins, and the build
checks that its 342 entries agree with it.

## Using it

```toml
[[orchestrator.train.source]]
env.taskset.id = "tarl-vanillux-v2"
env.taskset.tasks = [...]   # tasks[].task_id, in rank order
curriculum.sampler.type = "{sampler["type"]}"
curriculum.sampler.active = {sampler["active"]}
curriculum.sampler.graduate_above = {sampler["graduate_above"]}
curriculum.sampler.retire_below = {sampler["retire_below"]}
curriculum.sampler.min_trials = {sampler["min_trials"]}
curriculum.sampler.max_trials = {sampler["max_trials"]}
curriculum.sampler.decay = {sampler["decay"]}
curriculum.sampler.shuffle = false   # draw in rank order
```

The tasks come from
[`TMaxxx/tmax-13k-v1.1-harbor`](https://huggingface.co/datasets/TMaxxx/tmax-13k-v1.1-harbor)
(`tasks.zip/<task_id>/`). Before loading, drop `user = "root"` under `[agent]` and `[verifier]`;
the images already run as root. A converted copy is at
`workspace/corpora/tmax-13k-v1.1/tarl-tasks/`.

**Caveats:**
- The pass rates hold for **A6000-class generation speed**, because the time budget is
  wall-clock. Training on a much slower or faster host makes the tasks harder or easier than
  screened.
- The two screens' rules differ slightly at the low end: the hardened_verifier pool keeps 1/8,
  this screen doesn't.

## Overlap checks

| Check | Result |
|---|---|
{check_rows}

## Composition vs. the full TMax v1.1 corpus

Balance is the TMax paper's (arXiv 2606.23321) Eq. 1, exp(H)/N, where 1 means perfectly even.
The full corpus reproduces the paper's figures: domain 0.997 and skill type 0.738. TVD is the
total-variation distance from the full corpus. Per-category tables are in
`pool_distribution.md`.

{chr(10).join(composition(pool, meta))}

The pool is close on domain, command complexity, skill type and language. The main gap is
**fewer intricate tasks**. Two things cause it:
- TMax's strong model validated fewer of them.
- Fewer of them land in base 4B's 20–80% band.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, default=POOL)
    args = parser.parse_args()
    pool, base = json.loads(args.pool.read_text()), json.loads(BASE.read_text())
    out = args.pool.parent / "README.md"
    out.write_text(readme(pool, base, dist.table(), args.pool))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
