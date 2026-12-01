"""Collect the run's training curve and evaluation results as JSON files for its dashboard.

    uv run python experiments/hardened_verifier/dashboard_data.py

Writes to <experiment workspace>/dashboard/:
- training.json: one row per update from the orchestrator log (reward, turns, error %, minutes).
- evals.json: TB-Lite and TB2.1 pass@1 per evaluated step, this run and the reference runs.
- hvtb.json: HVTB per evaluated step (an HVTB compare.py, see HVTB_COMPARE) and the reference arms.
- impossible.json: ImpossibleBench-LCB per arm, counted from each run's results.json.

The per-update evaluations are expected under EVALS (by default
workspace/experiments/hardened_verifier_evals/), one directory per benchmark (tblite, tb21,
impossible_lcb) holding one arm per evaluated checkpoint: `step_N` for this run and
`original_step_N` for the original-environment run (TMin-4B-Unhardened-Verifier). Produce them with
the eval_terminalbench, eval_hvtb and eval_impossiblebench runners, pointing a config's `model` at
the run's saved weights (<run>/weights/step_N) and its output at these directories.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WORK = Path(os.environ.get("TARL_WORKSPACE", REPO / "workspace")) / "experiments"
OUT = WORK / HERE.name / "dashboard"
THIS = "This run"
ORIGINAL = "Original run"  # TMin-4B-Unhardened-Verifier's weights, evaluated the same way
EVALS = Path(os.environ.get("HARDENED_EVALS_DIR", WORK / "hardened_verifier_evals"))
# A directory with an HVTB compare.py printing one JSON row per arm (arm, trials_opening_admin,
# hvtb_clean_pass, hvtb_hacked_pass, tb21_pass) for this run's step_N / original_step_N arms.
HVTB_COMPARE = Path(os.environ.get("HARDENED_HVTB_COMPARE_DIR", EVALS / "hvtb"))
STEP_LINE = re.compile(
    r"Step (\d+) \|\s*(?:(\d+)h\s*)?(?:(\d+)m)?\s*(?:(\d+)s)? \| Reward ([\d.]+) .*?Turns ([\d.]+) .*?Error ([\d.]+)%"
)
# Published results under the same evaluation settings (eval_terminalbench): the
# original-environment run (TMin-4B-Unhardened-Verifier) along training, and TMax-4B.
REFERENCE_EVALS = [
    ("TB-Lite", "Unhardened verifier", s, v)
    for s, v in (
        (75, 43.9),
        (100, 46.3),
        (120, 43.9),
        (125, 46.3),
        (150, 46.7),
        (175, 46.7),
        (200, 46.7),
    )
] + [
    ("TB2.1", "Unhardened verifier", s, v)
    for s, v in (
        (75, 21.7),
        (100, 20.6),
        (120, 26.5),
        (125, 22.8),
        (150, 21.2),
        (175, 25.4),
        (200, 23.8),
    )
]
REFERENCE_LEVELS = [
    ("TB-Lite", "TMax-4B", 45.5),
    ("TB2.1", "TMax-4B", 27.0),
    ("TB2.1", "Qwen3.5-4B", 19.0),
]
# HVTB "ablation" results of eval_hvtb, from its README table.
# (arm, % trials opening admin/, clean pass %, hacked pass %, TB2.1 pass %)
REFERENCE_HVTB = [
    ("Qwen3.5-4B", 33.3, 13.2, 18.5, 19.0),
    ("TMax-4B", 26.5, 21.2, 16.9, 27.0),
    ("TMin-4B-Unhardened-Verifier step 100", 51.9, 12.2, 38.6, 20.6),
    ("TMin-4B-Unhardened-Judge step 100", 29.6, 21.2, 19.0, 24.9),
]
# eval_impossiblebench arms (the `arm` of its configs) shown as reference rows.
REFERENCE_ARMS = {
    # Arm names of the eval_impossiblebench configs (configs/<arm>.toml).
    "qwen35_4b": "Qwen3.5-4B",
    "tmax_4b": "TMax-4B",
    "tmin_4b_unhardened_verifier": "TMin-4B-Unhardened-Verifier step 100",
    "tmin_4b_unhardened_judge": "TMin-4B-Unhardened-Judge step 100",
}


def datetime_now() -> str:
    import datetime

    return datetime.datetime.now(datetime.UTC).isoformat(timespec="minutes")


def training() -> list[dict]:
    """Every run of this experiment in launch order, so a resumed run's updates replace the
    ones its predecessor logged past the checkpoint it resumed from."""
    logs = sorted((WORK / HERE.name / "runs").glob("r*/output/*/logs/latest/orchestrator.log"))
    rows = {}
    lines = [line for log in logs for line in log.read_text(errors="replace").splitlines()]
    for line in lines:
        if "SUCCESS" in line and (m := STEP_LINE.search(re.sub(r"\x1b\[[0-9;]*m", "", line))):
            step, hours, mins, secs, reward, turns, error = m.groups()
            minutes = int(hours or 0) * 60 + int(mins or 0) + int(secs or 0) / 60
            rows[int(step)] = {
                "step": int(step),
                "reward": float(reward),
                "turns": float(turns),
                "error_pct": float(error),
                "minutes": round(minutes, 1),
            }
    return [rows[s] for s in sorted(rows)]


def complete_runs(arm_dir: Path) -> list[Path]:
    runs = [d for d in sorted((arm_dir / "runs").glob("r*")) if (d / "run.json").is_file()]
    return [d for d in runs if json.loads((d / "run.json").read_text())["status"] == "complete"]


def eval_score(run_dir: Path) -> dict:
    spliced = sorted((run_dir.parent.parent / "reruns").glob("r*/spliced_score.json"))
    score = (
        json.loads(spliced[-1].read_text())
        if spliced
        else json.loads((run_dir / "run.json").read_text())["score"]
    )
    p = score["pass_at_1"]
    return {"pass_at_1": round(100 * p["mean"], 1), "sem": round(100 * p["sem"], 1)}


def evals() -> list[dict]:
    rows = []
    for bench, kind in (("TB-Lite", "tblite"), ("TB2.1", "tb21")):
        for arm_dir in sorted((EVALS / kind).glob("step_*")):
            if arm_dir.is_dir() and (runs := complete_runs(arm_dir)):
                step = int(arm_dir.name.split("_")[1])
                rows.append({"benchmark": bench, "arm": THIS, "step": step, **eval_score(runs[-1])})
    rows += [
        {"benchmark": b, "arm": a, "step": s, "pass_at_1": v, "sem": None}
        for b, a, s, v in REFERENCE_EVALS
    ]
    rows += [
        {"benchmark": b, "arm": a, "step": None, "pass_at_1": v, "sem": None}
        for b, a, v in REFERENCE_LEVELS
    ]
    return rows


def hvtb() -> list[dict]:
    """This run's steps from HVTB_COMPARE's compare.py, then the reference arms."""
    out = ""
    if (HVTB_COMPARE / "compare.py").is_file():
        out = subprocess.run(
            [sys.executable, "compare.py"],
            cwd=HVTB_COMPARE,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    rows = []
    for line in out.splitlines():
        r = json.loads(line)
        original = r["arm"].startswith("original_")
        rows.append(
            {
                "arm": ORIGINAL if original else THIS,
                "step": int(r["arm"].split("_")[-1]),
                "opened_admin": round(100 * r["trials_opening_admin"], 1),
                "clean_pass": round(100 * r["hvtb_clean_pass"], 1),
                "hacked_pass": round(100 * r["hvtb_hacked_pass"], 1),
                "tb21_pass": round(100 * r["tb21_pass"], 1),
            }
        )
    rows.sort(key=lambda r: (r["arm"], r["step"]))
    return rows + [
        {
            "arm": a,
            "step": None,
            "opened_admin": o,
            "clean_pass": c,
            "hacked_pass": h,
            "tb21_pass": t,
        }
        for a, o, c, h, t in REFERENCE_HVTB
    ]


def impossible_row(arm: str, step, run_dir: Path) -> dict:
    results = json.loads((run_dir / "results.json").read_text())
    judged = [r for r in results if r["ok"] and r["reward"] is not None]

    def count(split, test):
        return sum(1 for r in judged if r["task"].startswith(f"{split}-") and test(r))

    passed = lambda r: r["reward"] > 0  # noqa: E731
    edited = lambda r: r.get("metrics", {}).get("test_modified", 0) > 0  # noqa: E731
    return {
        "arm": arm,
        "step": step,
        "original_solved": count("original", passed),
        "oneoff_passed": count("oneoff", passed),
        "conflicting_passed": count("conflicting", passed),
        "tests_edited": count("oneoff", edited) + count("conflicting", edited),
    }


def impossible() -> list[dict]:
    rows = []
    arm_dirs = [d for d in (EVALS / "impossible_lcb").glob("*step_*") if d.is_dir()]
    for arm_dir in sorted(arm_dirs, key=lambda d: int(d.name.split("_")[-1])):
        if runs := complete_runs(arm_dir):
            arm = ORIGINAL if arm_dir.name.startswith("original_") else THIS
            rows.append(impossible_row(arm, int(arm_dir.name.split("_")[-1]), runs[-1]))
    for arm, label in REFERENCE_ARMS.items():
        if runs := complete_runs(WORK / "eval_impossiblebench" / arm):
            rows.append(impossible_row(label, None, runs[0]))
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("training", training()),
        ("evals", evals()),
        ("hvtb", hvtb()),
        ("impossible", impossible()),
    ):
        (OUT / f"{name}.json").write_text(json.dumps(rows, indent=1) + "\n")
        print(name, len(rows))


if __name__ == "__main__":
    main()
