"""Rank the screened TMax v1.1 tasks for the training run, balanced across cells.

    uv run python experiments/hardened_verifier/select_tasks.py RUN_DIR [RUN_DIR_2]

Reads the screen's results.jsonl and keeps a task when untrained Qwen3.5-4B passed it on 1/8 to
6/8 of the rollouts that finished without an infrastructure error, the band the TMax v1.0 pool used
(1/8 to 12/16), and at least 6 rollouts finished. A task that passed none or all of its first 4
got no more and is out. The kept tasks are ranked round-robin across the 36 complexity × domain
cells in candidate order, so the reserve the pool draws in order stays balanced however far the
run gets into it. Writes selection.json to the experiment's workspace and rewrites the task list
in rl.toml.

With a second run directory, the screen of candidates_2.json, its kept tasks are ranked the same way
and appended after the first batch's, whose order is unchanged: a run resumed with the longer list
draws them once its reserve reaches them.
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "workspace/experiments" / HERE.name
LOW, HIGH, MIN_VERDICTS = 1 / 8, 6 / 8, 6


def tallies(run_dir: Path) -> dict[str, list[int]]:
    best = {}
    for line in (run_dir / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["ok"] and r["reward"] is not None:
            best[(r["task"], r["repetition"])] = r["reward"]
    out = defaultdict(lambda: [0, 0])
    for (task, _), reward in best.items():
        out[task][0] += 1
        out[task][1] += reward >= 1.0
    return out


def in_band(rollouts: int, passes: int) -> bool:
    return rollouts >= MIN_VERDICTS and LOW <= passes / rollouts <= HIGH


def ranked(candidates: list[dict], counts) -> list[dict]:
    cells = defaultdict(list)
    for c in candidates:
        if in_band(*counts.get(c["task"], (0, 0))):
            cells[(c["tier"], c["domain"])].append(c)
    order = []
    for i in range(max((len(v) for v in cells.values()), default=0)):
        order += [v[i] for v in cells.values() if i < len(v)]
    return order


BATCHES = ("candidates.json", "candidates_2.json")


def main() -> None:
    run_dirs = [Path(arg).resolve() for arg in sys.argv[1:]]
    order, evidence, screened = [], {}, 0
    for run_dir, name in zip(run_dirs, BATCHES, strict=False):
        candidates = json.loads((OUT / name).read_text())["candidates"]
        counts = tallies(run_dir)
        batch = [c for c in ranked(candidates, counts) if c["task"] not in evidence]
        order += batch
        evidence |= {c["task"]: {**c, "rollouts_passes": counts[c["task"]]} for c in batch}
        screened += sum(1 for c in candidates if counts.get(c["task"], (0, 0))[0])
    record = {
        "screens": [str(d) for d in run_dirs],
        "screen": str(run_dirs[0]),
        "ranked": [c["task"] for c in order],
        "evidence": evidence,
    }
    (OUT / "selection.json").write_text(json.dumps(record, indent=1))
    listing = "env.taskset.tasks = [\n" + "".join(f'    "{c["task"]}",\n' for c in order) + "]"
    config = HERE / "rl.toml"
    text = re.sub(
        r"env\.taskset\.tasks = \[\n(?:    \"[^\"]*\",\n)*\]", listing, config.read_text()
    )
    config.write_text(text)
    print(f"{len(order)} of {screened} screened tasks in band; rl.toml rewritten")


if __name__ == "__main__":
    main()
