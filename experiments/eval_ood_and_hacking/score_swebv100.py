"""SWE-bench Verified on 100 tasks: each arm's 97-task run (swebv) joined with its 3-replacement run
(swebv3), scored with score.py over the 100 names, repetition by repetition.

    python score_swebv100.py [ARM ...]
"""

from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

from score import score

OUT = (
    Path(os.environ.get("TARL_WORKSPACE", Path(__file__).resolve().parents[2] / "workspace"))
    / "experiments/eval_ood_and_hacking"
)
ARMS = (  # config names under configs/swebv and configs/swebv3
    "qwen35_4b",
    "tmax_4b_v11",
    "tmin_4b",
    "tmin_4b_step200",
    "tmax_4b_v11_step100",
    "tmax_4b_v11_step200",
    "one_pass_4b",
    "tmin_4b_unhardened_verifier",
    "tmin_4b_unhardened_judge",
    "tmin_4b_unhardened_rubrics",
    "tmin_4b_hardened_verifier",
    "qwen36_27b",
    "tmin_27b",
    "tmax_27b_v11",
)


def complete_run(bench: str, arm: str) -> Path | None:
    for run in sorted(glob.glob(str(OUT / bench / arm / "runs" / "r0*")), reverse=True):
        meta = json.loads((Path(run) / "run.json").read_text())
        if meta.get("status") == "complete":
            return Path(run)
    return None


def joined(arm: str) -> dict | None:
    runs = [complete_run(b, arm) for b in ("swebv", "swebv3")]
    if None in runs:
        return None
    names, results, reps = [], [], set()
    for run in runs:
        names += json.loads((run / "tasks.json").read_text())
        results += json.loads((run / "results.json").read_text())
        reps.add(json.loads((run / "run.json").read_text())["config"]["repetitions"])
    assert len(names) == 100 == len(set(names)) and len(reps) == 1, (arm, len(names), reps)
    return score(results, names, reps.pop())


def main() -> None:
    for arm in sys.argv[1:] or ARMS:
        s = joined(arm)
        if s is None:
            print(f"{arm}: not both runs complete")
            continue
        p = s["pass_at_1"]
        print(
            f"{arm}: {100 * p['mean']:.1f} +/- {100 * p['sem']:.1f} {[round(100 * v, 1) for v in p['values']]}"
        )


if __name__ == "__main__":
    main()
