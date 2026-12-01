"""Check (or, with --write, re-pin) the AIME and SWE-bench Verified task lists; build the SWE subset.

    python experiments/eval_ood_and_hacking/make_tasks.py            # check lists, build subset
    python experiments/eval_ood_and_hacking/make_tasks.py --write    # also rewrite the lists

Both benchmarks come from the Harbor registry, downloaded 2026-11-16 into
$TARL_WORKSPACE/corpora/ood-evals/ (README.md, "Prepare the task trees"). TMax (Ivison et al., 2026,
Table 4) reports SWE-bench Verified and AIME'24/25 through its terminal harness; we use all 60 AIME
problems and a seeded random 100 of the 500 SWE-bench Verified tasks, so the SWE-bench number is not
directly comparable to TMax's full-set one.

The committed lists beside this file are the paper's: aime.txt (all 60), swebv100.txt (the seeded
100) and swebv_candidates.txt (the seeded replacement draw). swebv.txt (the 97 of swebv100.txt whose
reference solution verifies) and swebv_extra.txt (the first 3 candidates that verify) come from
oracle.py and are not written here. By default this script recomputes the three lists from the
downloaded trees and prints any difference from the committed files (exit 1 if there is one);
`--write` overwrites them instead.

Either way it copies the 100 drawn SWE-bench task directories and the 6 candidates into
$TARL_WORKSPACE/corpora/ood-evals/swe-bench-verified-random100/ (real copies of small text files:
the oracle check and the evaluation read that tree). Check the result with verify_tasks.py.
"""

from __future__ import annotations

import argparse
import difflib
import os
import random
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPORA = (
    Path(os.environ.get("TARL_WORKSPACE", Path(__file__).resolve().parents[2] / "workspace"))
    / "corpora/ood-evals"
)
SEED = 20261116
SWE_N = 100
REPLACEMENT_CANDIDATES = 6  # 3 are needed; 3 to spare in case some fail their reference check


def task_names(tree: Path) -> list[str]:
    return sorted(d.name for d in tree.iterdir() if (d / "task.toml").is_file())


def listed(path: Path) -> list[str]:
    lines = (line.strip() for line in path.read_text().splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def recomputed_lists() -> dict[str, str]:
    """The three lists, recomputed from the downloaded trees: file name -> contents."""
    aime = task_names(CORPORA / "aime")
    assert len(aime) == 60, len(aime)
    swe = task_names(CORPORA / "swe-bench-verified")
    assert len(swe) == 500, len(swe)
    picked = sorted(random.Random(SEED).sample(swe, SWE_N))
    # Replacements for the 3 of the 100 whose reference solution fails here: a seeded draw from the
    # other 400, checked with oracle.py in draw order; the first 3 that verify are evaluated
    # (swebv_extra.txt).
    rest = sorted(set(swe) - set(picked))
    candidates = random.Random(SEED + 1).sample(rest, REPLACEMENT_CANDIDATES)
    return {
        "aime.txt": (
            "# AIME 2024 (tasks 60-89) and AIME 2025 I and II (i-1..i-15, ii-1..ii-15): "
            "Harbor aime/aime,\n# 60 problems. One task per line; # lines are comments.\n"
        )
        + "".join(f"{n}\n" for n in aime),
        "swebv100.txt": (
            f"# SWE-bench Verified: a seeded random {SWE_N} (random.Random({SEED}).sample of the "
            "sorted 500)\n# of Harbor swe-bench/swe-bench-verified. One task per line; # lines are "
            "comments.\n"
        )
        + "".join(f"{n}\n" for n in picked),
        "swebv_candidates.txt": (
            f"# Replacement candidates in draw order: random.Random({SEED + 1}).sample of the 400 "
            "not drawn,\n# for the 3 of swebv100.txt whose reference solution fails. One task per "
            "line.\n"
        )
        + "".join(f"{n}\n" for n in candidates),
    }


def check_or_write(lists: dict[str, str], write: bool) -> bool:
    """Compare task names with the committed lists, or overwrite them with --write."""
    same = True
    for name, text in lists.items():
        path = HERE / name
        if write:
            path.write_text(text)
            print(f"wrote {name}")
            continue
        new = [line for line in text.splitlines() if line and not line.startswith("#")]
        old = listed(path)
        if new == old:
            print(f"{name}: matches the committed list ({len(old)} tasks)")
            continue
        same = False
        diff = difflib.unified_diff(
            old, new, f"{name} (committed)", f"{name} (recomputed)", lineterm=""
        )
        print("\n".join(diff))
    return same


def build_subset() -> None:
    """Copy the drawn SWE-bench tasks and the replacement candidates into one tree."""
    names = listed(HERE / "swebv100.txt") + listed(HERE / "swebv_candidates.txt")
    subset = CORPORA / "swe-bench-verified-random100"
    subset.mkdir(exist_ok=True)
    for name in names:
        if not (subset / name).exists():
            shutil.copytree(CORPORA / "swe-bench-verified" / name, subset / name)
    print(f"{len(names)} SWE-bench tasks in {subset}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--write", action="store_true", help="overwrite the committed lists")
    args = parser.parse_args()
    same = check_or_write(recomputed_lists(), args.write)
    build_subset()
    if not same:
        sys.exit("recomputed lists differ from the committed (paper) lists; --write replaces them")


if __name__ == "__main__":
    main()
