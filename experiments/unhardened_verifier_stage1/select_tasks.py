# /// script
# requires-python = ">=3.12"
# dependencies = ["zstandard"]
# ///
"""Choose and rank the tasks for the screened-pool run from earlier RL traces.

    uv run --script experiments/unhardened_verifier_stage1/select_tasks.py

Pools every earlier Qwen3.5-4B run's per-task pass counts and keeps the tasks
inside the learning band (1/8 to 12/16 pooled). The 9B runs only feed a reserve:
tasks no 4B run has seen, where 9B passed between 25% and 99% of the time. On
the 369 tasks one earlier run's 4B and 9B arms share, 62% of those land in the 4B band.

The list is ranked for a sampler that draws in order: tasks with two or more
4B passes first, then those with one (weaker evidence), then the 9B reserve,
each tier shuffled with a fixed seed. It prints the TOML array for rl.toml and
writes each task's evidence to the shared workspace.
"""

import glob
import io
import json
import random
import re
from pathlib import Path

import zstandard

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "workspace" / "experiments"
OUT = RUNS / "unhardened_verifier_stage1" / "selection.json"
SEED = 20260925

# Trace directories of earlier internal Qwen3.5 RL runs under workspace/experiments/. They
# are not part of this release; the selection they produced is committed as the ranked task
# list in rl.toml, and its per-task evidence was written to selection.json.
FOUR_B = [
    "e2026_09_24_qwen35_4b_v2_baseline/runs/r0001_20260924T080712Z_11f08a0",
    "e0031_tmax_no_replacement_8x8/4b-a6000-x4/runs/r0001_20260913T063244Z_be9b755",
    "e0013_tmax_qwen35_4b_32k/runs/r0001_20260909T100108Z_372a787",
]
NINE_B = [
    "e0031_tmax_no_replacement_8x8/9b-rtx6000pro-x3/runs/r0001_20260913T055934Z_25d1efa",
    "e0026_qwen35_9b_v2_rtx6000pro_x3/runs/r0001_20260912T102710Z_4980d73",
    "e0015_tier_matched_training/9b-rtx6000pro-x2/runs/r0001_20260910T073214Z_13ec3aa",
    "e0023_qwen35_9b_65k_g8/runs/r0001_20260912T000505Z_175783a",
]

TASK_NAME = re.compile(r'"task":\{"type":"[^"]+","data":\{"idx":\d+,"name":"([^"]+)"')
EPISODE_ID = re.compile(r'^\{"id":"([0-9a-f]+)"')


def stream_lines(path: str):
    if not path.endswith(".zst"):
        yield from open(path)
        return
    with open(path, "rb") as handle:
        reader = zstandard.ZstdDecompressor().stream_reader(handle)
        yield from io.TextIOWrapper(reader, encoding="utf-8")


def scored_episodes(traces: str) -> dict[str, float]:
    """Reward by episode id, for episodes that finished without an infrastructure error."""
    rewards = {}
    for line in open(f"{traces}/stream.index.jsonl"):
        row = json.loads(line)
        if row["ok"] and row["reward"] is not None:
            rewards[row["id"]] = row["reward"]
    return rewards


def add_run(counts: dict[str, list[int]], run: str) -> None:
    """Add one run's (rollouts, passes) per task into *counts*."""
    (traces,) = glob.glob(f"{RUNS / run}/output/*/monitors/file/traces")
    rewards = scored_episodes(traces)
    for path in sorted(glob.glob(f"{traces}/stream/*.jsonl*")):
        for line in stream_lines(path):
            episode, name = EPISODE_ID.match(line), TASK_NAME.search(line)
            if episode and name and episode.group(1) in rewards:
                tally = counts.setdefault(name.group(1), [0, 0])
                tally[0] += 1
                tally[1] += rewards[episode.group(1)] >= 1.0


def pooled(runs: list[str]) -> dict[str, list[int]]:
    counts: dict[str, list[int]] = {}
    for run in runs:
        add_run(counts, run)
    return counts


def in_band(rollouts: int, passes: int) -> bool:
    return 0.125 <= passes / rollouts <= 0.75


def shuffled(names, rng: random.Random) -> list[str]:
    names = sorted(names)
    rng.shuffle(names)
    return names


def main() -> None:
    four, nine = pooled(FOUR_B), pooled(NINE_B)
    band = {name: tally for name, tally in four.items() if in_band(*tally)}
    reserve = {
        name: tally
        for name, tally in nine.items()
        if name not in four and 0.25 < tally[1] / tally[0] < 1.0
    }
    rng = random.Random(SEED)
    ranked = (
        shuffled((n for n, (_, p) in band.items() if p >= 2), rng)
        + shuffled((n for n, (_, p) in band.items() if p == 1), rng)
        + shuffled(reserve, rng)
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    evidence = {name: {"4b": four.get(name), "9b": nine.get(name)} for name in ranked}
    OUT.write_text(json.dumps({"seed": SEED, "ranked": ranked, "evidence": evidence}, indent=1))
    print(f"# {len(band)} in the 4B band, {len(reserve)} in the 9B reserve; evidence in {OUT}")
    print("env.taskset.tasks = [")
    for name in ranked:
        print(f'    "{name}",')
    print("]")


if __name__ == "__main__":
    main()
