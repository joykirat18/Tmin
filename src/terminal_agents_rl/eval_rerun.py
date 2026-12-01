"""Rerun the trials of a finished evaluation that ended without a verdict.

A trial has a verdict when it finished cleanly with a reward. Trials whose verdict
was read back from saved verifier output (``recovered.json``, written by
``recover_verdicts.py``) count as having one. Each remaining trial is run again as
a fresh episode with its repetition's seed, and the new row replaces the original
in a spliced copy of the results. The original run's files are never modified.
"""

import json
from pathlib import Path

type Trial = tuple[str, int]


def has_verdict(row) -> bool:
    return bool(row["ok"]) and row["reward"] is not None


def _recovered(run_dir: Path) -> dict[Trial, float]:
    path = run_dir / "recovered.json"
    entries = json.loads(path.read_text()) if path.exists() else []
    return {(entry["task"], entry["repetition"]): entry["reward"] for entry in entries}


def with_recovered(run_dir: Path) -> list[dict]:
    """The run's results, with recovered verdicts filled in."""
    found = _recovered(run_dir)
    rows = json.loads((run_dir / "results.json").read_text())
    return [
        {**row, "ok": True, "reward": found[trial]}
        if (trial := (row["task"], row["repetition"])) in found
        else row
        for row in rows
    ]


def pending(run_dir: Path) -> list[Trial]:
    """Trials still without a verdict, in the order the run recorded them."""
    return [
        (row["task"], row["repetition"]) for row in with_recovered(run_dir) if not has_verdict(row)
    ]


def splice(run_dir: Path, reruns: list[dict]) -> list[dict]:
    """The run's results with each rerun row in place of the trial it repeats."""
    replacement = {(row["task"], row["repetition"]): row for row in reruns}
    return [
        {**replacement[trial], "rerun_of": row["trace_id"]}
        if (trial := (row["task"], row["repetition"])) in replacement
        else row
        for row in with_recovered(run_dir)
    ]
