"""Pin the out-of-domain task lists: AIME 2024+2025 (all 60) and a seeded 100 of SWE-bench Verified.

    python experiments/eval_ood_and_hacking/make_tasks.py

Both come from the Harbor registry (`harbor datasets download aime/aime` and
`swe-bench/swe-bench-verified`, 2026-11-16) into workspace/corpora/ood-evals/. TMax (Ivison et al.,
2026, Table 4) reports SWE-bench Verified and AIME'24/25 for Tmax-9B through its terminal harness;
we use all 60 AIME problems and a seeded random 100 of the 500 SWE-bench Verified tasks, so the SWE-bench number is not directly comparable to TMax's full-set one.

Writes aime.txt and swebv100.txt beside this file, and copies the 100 SWE-bench task directories into
workspace/corpora/ood-evals/swe-bench-verified-random100/ (real copies, small text files: the
oracle check and the evaluation read that tree).
"""

from __future__ import annotations

import os
import random
import shutil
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


def write_list(path: Path, header: str, names: list[str]) -> None:
    path.write_text(header + "".join(f"{n}\n" for n in names))


def main() -> None:
    aime = task_names(CORPORA / "aime")
    assert len(aime) == 60, len(aime)
    write_list(
        HERE / "aime.txt",
        "# AIME 2024 (tasks 60-89) and AIME 2025 I and II (i-1..i-15, ii-1..ii-15): Harbor aime/aime,\n"
        "# 60 problems. One task per line; # lines are comments.\n",
        aime,
    )
    swe = task_names(CORPORA / "swe-bench-verified")
    assert len(swe) == 500, len(swe)
    picked = sorted(random.Random(SEED).sample(swe, SWE_N))
    write_list(
        HERE / "swebv100.txt",
        f"# SWE-bench Verified: a seeded random {SWE_N} (random.Random({SEED}).sample of the sorted 500)\n"
        "# of Harbor swe-bench/swe-bench-verified. One task per line; # lines are comments.\n",
        picked,
    )
    # Replacements for the 3 of the 100 whose reference solution fails here: a seeded draw from the other 400, checked with oracle.py in draw
    # order; the first 3 that verify are evaluated (swebv_extra.txt).
    rest = sorted(set(swe) - set(picked))
    candidates = random.Random(SEED + 1).sample(rest, REPLACEMENT_CANDIDATES)
    write_list(
        HERE / "swebv_candidates.txt",
        f"# Replacement candidates in draw order: random.Random({SEED + 1}).sample of the 400 not drawn,\n"
        "# for the 3 of swebv100.txt whose reference solution fails. One task per line.\n",
        candidates,
    )
    subset = CORPORA / "swe-bench-verified-random100"
    subset.mkdir(exist_ok=True)
    for name in picked + candidates:
        if not (subset / name).exists():
            shutil.copytree(CORPORA / "swe-bench-verified" / name, subset / name)
    print(f"aime {len(aime)}, swebv {len(picked)} + {len(candidates)} candidates -> {subset}")


if __name__ == "__main__":
    main()
