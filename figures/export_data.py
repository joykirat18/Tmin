"""Write figures/data/*.csv, the plotted values of every paper figure and table, from raw run outputs.

    python figures/export_data.py WORKSPACE

This documents how each CSV was derived. It reads the paper runs' raw outputs, which are not
released, so it does not run for outsiders; `make_figures.py` needs only the CSVs it writes. The
standard library is enough.

WORKSPACE is the `TARL_WORKSPACE` the paper runs wrote to. They were run before the experiment
folders got their public names, so their outputs sit under the old directory names below; the
`experiments/` folder each one corresponds to in this repo is given beside it.

- Training runs (prime-rl's file monitor, `output/<run>/monitors/file/metrics.jsonl`):
  TMin-4B (`experiments/tmin_4b`), resumed five times, so each update is read from the run segment
  that produced it (TMIN_SEGMENTS); Single-Visit (`experiments/one_pass_and_pool_size`, config
  `n6837v11onepassll`), updates 1-100 and 101-200 in two segments. Single-Visit's group outcomes come
  from each segment's `analysis/{steps,tasks}.csv` (the trace-stream summary of `onepass_analysis.py`).
- TerminalBench evaluations (`experiments/eval_terminalbench`): `<bench>/<arm>/runs/<run>/score.json`.
  An arm pools every repetition of its complete runs (completed == expected, not STOPPED or
  FAILED_START); mean and standard error over the pooled repetitions.
- Distinct tasks per pool-size run at update 100: `analysis/tasks_seen.csv`, written by
  `figures/tasks_seen.py` from each run's sampler checkpoint.
- AIME and SWE-bench Verified (`experiments/eval_ood_and_hacking`): AIME from the latest complete
  run's `score.json`; SWE-bench Verified joins the 97-task `swebv` run with the 3-task `swebv3` run
  and scores the 100 tasks repetition by repetition (`score_swebv100.py`).
- Reward-hacking figures (rise, interventions, hardened): these runs' evaluation outputs are not
  in the workspace above. Their numbers are transcribed below (RH_*) from the evaluation tables of
  the runs (`experiments/{hardened_verifier,unhardened_verifier,unhardened_judge,
  unhardened_rubrics,eval_hvtb,eval_impossiblebench,eval_ood_and_hacking}/README.md`, and the
  per-checkpoint evaluation records of the hardened and unhardened verifier-only runs). Hack-Verifiable
  TerminalBench is a count of hacked passes out of 189 trials, ImpossibleBench a count of problems
  out of 103; both are kept as counts so the percentages are exact.
"""

from __future__ import annotations

import csv
import functools
import json
import math
import statistics
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"

# ------------------------------------------------------------------ raw-output locations
TMIN_RUNS = "experiments/e2026_11_04_tmax_v11_zpd_pool_train/runs"  # experiments/tmin_4b
TMIN_SEGMENTS = (  # run segment -> the updates taken from it (later resumes overwrite earlier ones)
    ("r0001_20261105T030743Z_fc3b1d8", 1, 20),
    ("r0001_20261105T151508Z_fc3b1d8", 21, 100),
    ("r0001_20261109T075708Z_fc3b1d8", 101, 110),
    ("r0001_20261110T024936Z_fc3b1d8", 111, 140),
    ("r0001_20261111T180859Z_fc3b1d8", 141, 160),
    ("r0001_20261113T082950Z_fc3b1d8", 161, 200),
)
# experiments/one_pass_and_pool_size, config n6837v11onepassll
ONEPASS_RUNS = "experiments/e2026_11_01_pool_size_scaling/n6837v11onepassll/runs"
ONEPASS_SEGMENTS = (
    ("r0001_20261111T070759Z_17da0cb", 1, 100),
    ("r0001_20261115T195036Z_17da0cb", 101, 200),
)
TB_EVALS = "experiments/e2026_11_05_pool_size_v1_evals"  # experiments/eval_terminalbench
OOD_EVALS = "experiments/e2026_11_16_ood_evals"  # experiments/eval_ood_and_hacking

POOL = "curriculum/tmax-v11/sampler/pool/"
REWARD = "train/agg/all/agent/reward/mean"
LIVE_GROUPS = 8  # live (non-dead) groups that fill one update

# Public arm name (eval_terminalbench / eval_ood_and_hacking configs) -> (TerminalBench arm, OOD arm)
# in the paper runs' outputs.
ARMS = {
    "qwen35_4b": ("base_ada4", "base"),
    "one_pass_4b": ("n6837v11onepassll_step100_ada4", "onepass_step100"),
    "tmin_4b": ("pool790_step100_ada4", "pool790_step100"),
    "tmax_4b_v11": ("tmax4bv11_ada4", "tmax4bv11"),
    "qwen36_27b": ("q27b_base_h4", "q27b_base"),
    "tmin_27b": ("q27b_step100_h4", "q27b_step100"),
    "tmax_27b_v11": ("tmax27bv11_step200_h4", "tmax27bv11_step200"),
    "tmax_4b_v11_step100": ("tmax4bv11_step100_ada4", None),
    "tmax_4b_v11_step200": ("tmax4bv11_step200_ada4", None),
    "tmin_27b_judge": ("q27b_v13f_step110_h4", None),
    **{f"tmin_4b_step{u}": (f"pool790_step{u}_ada4", None) for u in range(25, 201, 25)},
    **{
        f"one_pass_4b_step{u}": (f"n6837v11onepassll_step{u}_ada4", None)
        for u in (25, 50, 125, 150, 175, 200)
    },
    **{
        f"pool_size_n{n}_step100": (f"n{n}v11{s}_step100_ada4", None)
        for n, s in ((10, "ll"), (25, "ll"), (50, ""), (100, ""))
    },
}
MODEL = {  # arm -> name in the paper
    "qwen35_4b": "Qwen3.5-4B",
    "one_pass_4b": "Single-Visit",
    "tmin_4b": "TMin-4B",
    "tmax_4b_v11": "TMax-4B",
    "qwen36_27b": "Qwen3.6-27B",
    "tmin_27b": "TMin-27B",
    "tmax_27b_v11": "TMax-27B",
}
BENCH = {"tblite": "TB-Lite", "tb21": "TB 2.1", "aime": "AIME 24/25", "swebv": "SWE-bench Verified"}

FIG_FIELDS = ["figure", "panel", "series", "x_kind", "x", "metric", "value", "se", "n"]


# ------------------------------------------------------------------ helpers
def mean_se(values: list[float]) -> tuple[float, float]:
    se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return statistics.fmean(values), se


def write(name: str, fields: list[str], rows: list[dict], header: str) -> None:
    path = DATA / name
    with path.open("w", newline="") as f:
        for line in header.strip().splitlines():
            f.write(f"# {line}\n")
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def fmt(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x)


def metrics(run_dir: Path) -> dict[int, dict]:
    """update -> every metric the file monitor logged for it."""
    path = next(run_dir.glob("output/*/monitors/file/metrics.jsonl"))
    out: dict[int, dict] = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get("step") is not None:
            out.setdefault(int(row["step"]), {}).update(row)
    return out


@functools.cache
def stitched(runs: Path, segments) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for run, first, last in segments:
        per = metrics(runs / run)
        out.update({u: per[u] for u in range(first, last + 1) if u in per})
    return out


# ------------------------------------------------------------------ training-run figures
def onepass_steps(ws: Path) -> dict[int, dict]:
    steps = {}
    for run, first, last in ONEPASS_SEGMENTS:
        with (ws / ONEPASS_RUNS / run / "analysis/steps.csv").open() as f:
            for r in csv.DictReader(f):
                if first <= int(r["step"]) <= last:
                    steps[int(r["step"])] = r
    # Group outcomes recounted from tasks.csv (infrastructure failures left out) must agree.
    for run, first, last in ONEPASS_SEGMENTS:
        counts: dict[int, dict[str, int]] = {}
        with (ws / ONEPASS_RUNS / run / "analysis/tasks.csv").open() as f:
            for r in csv.DictReader(f):
                if first <= int(r["step"]) <= last and r["outcome"] != "failed":
                    c = counts.setdefault(int(r["step"]), {})
                    c[r["outcome"]] = c.get(r["outcome"], 0) + 1
        for u, c in counts.items():
            assert all(c.get(k, 0) == int(steps[u][k]) for k in ("mixed", "all_pass", "all_fail"))
    assert sorted(steps) == list(range(1, 201))
    return steps


def broad_sweep(ws: Path) -> None:
    reward = stitched(ws / ONEPASS_RUNS, ONEPASS_SEGMENTS)
    steps = onepass_steps(ws)
    rows = []
    for u in range(1, 201):
        s = steps[u]
        for panel, metric, value in (
            ("a", "new_envs", int(s["tasks_drawn"])),
            ("b", "mean_reward", round(reward[u][REWARD], 4)),
            ("c", "groups_mixed", int(s["mixed"])),
            ("c", "groups_all_pass", int(s["all_pass"])),
            ("c", "groups_all_fail", int(s["all_fail"])),
        ):
            rows.append(
                dict(
                    figure="broad_sweep",
                    panel=panel,
                    series="Single-Visit",
                    x_kind="update",
                    x=u,
                    metric=metric,
                    value=value,
                )
            )
    write(
        "broad_sweep.csv",
        FIG_FIELDS,
        rows,
        """
Figure 1 (broad_sweep): Single-Visit (Qwen3.5-4B, one pass over 6,837 TMax environments), per update.
new_envs: environments drawn for the first time (each is drawn once), so distinct environments
visited by update U is the running sum; panel (a) multiplies by 0.276 GB per image (paper text).
mean_reward: mean training reward of the update (train/agg/all/agent/reward/mean).
groups_*: rollout groups of the update by outcome (16 rollouts each; infrastructure failures left
out). A group is dead when all its rollouts pass or all fail. se, n unused.
""",
    )


def recipe(ws: Path) -> None:
    per = stitched(ws / TMIN_RUNS, TMIN_SEGMENTS)
    assert sorted(per) == list(range(1, 201))
    rows = [  # before update 1: 64 active, the rest of the 790-task ZPD pool in reserve
        dict(figure="recipe", panel="b", series="TMin", x_kind="update", x=0, metric=m, value=v)
        for m, v in (
            ("reserve", 726),
            ("active", 64),
            ("mastered", 0),
            ("capped", 0),
            ("exhausted", 0),
        )
    ]
    for u in range(1, 201):
        p = {k: per[u][POOL + k] for k in ("reserve", "active", "graduated", "capped", "exhausted")}
        for metric, key in (
            ("reserve", "reserve"),
            ("active", "active"),
            ("mastered", "graduated"),
            ("capped", "capped"),
            ("exhausted", "exhausted"),
        ):
            rows.append(
                dict(
                    figure="recipe",
                    panel="b",
                    series="TMin",
                    x_kind="update",
                    x=u,
                    metric=metric,
                    value=int(p[key]),
                )
            )
        rows.append(
            dict(
                figure="recipe",
                panel="c",
                series="TMin",
                x_kind="update",
                x=u,
                metric="mean_active_rate",
                value=round(per[u][POOL + "mean_active_rate"], 4),
            )
        )
    write(
        "recipe.csv",
        FIG_FIELDS,
        rows,
        """
Figure 2 (recipe), panels (b) and (c): TMin-4B's streaming-pool state after each update, as its
sampler logged it. Panel (a) is a schematic (static/recipe_panel_a.png).
mastered: environments retired as mastered (estimated pass rate > 85%).
capped: retired after six visits (96 rollouts); exhausted: retired with pass rate < 5% after two
visits; discarded = capped + exhausted. reserve/active: ZPD-pool environments not yet drawn / in
the 64-environment active set. mean_active_rate: mean estimated pass rate of the active set.
""",
    )


def dead_groups(ws: Path) -> None:
    per = stitched(ws / TMIN_RUNS, TMIN_SEGMENTS)
    steps = onepass_steps(ws)
    rows = []
    for u in range(1, 101):
        rows.append(
            dict(
                figure="dead_groups",
                panel="a,b",
                series="TMin",
                x_kind="update",
                x=u,
                metric="tasks_drawn",
                value=int(per[u]["progress/tasks"]),
            )
        )
        for metric in ("mixed", "all_pass", "all_fail"):
            rows.append(
                dict(
                    figure="dead_groups",
                    panel="a,b",
                    series="Single-Visit",
                    x_kind="update",
                    x=u,
                    metric=f"groups_{metric}",
                    value=int(steps[u][metric]),
                )
            )
    write(
        "dead_groups.csv",
        FIG_FIELDS,
        rows,
        f"""
Figure 3 (dead_groups): dead rollout groups in the first 100 updates.
TMin: tasks_drawn = tasks the orchestrator drew to fill the update (progress/tasks); every update
keeps {LIVE_GROUPS} live groups, so the update's dead share is 1 - {LIVE_GROUPS} / tasks_drawn.
Single-Visit: groups by outcome from its trace analysis, as in broad_sweep.csv; dead share =
(all_pass + all_fail) / all groups. Panel (b) pools the 100 updates.
""",
    )


def table2_cost(ws: Path) -> None:
    rows = []
    for series, runs, segments in (
        ("TMin", TMIN_RUNS, TMIN_SEGMENTS),
        ("Single-Visit", ONEPASS_RUNS, ONEPASS_SEGMENTS),
    ):
        per = stitched(ws / runs, segments)
        for u in range(1, 201):
            m = per[u]
            rows.append(
                dict(
                    series=series,
                    update=u,
                    step_seconds=round(m["time/step"], 1),
                    rollouts=m["progress/rollouts"],
                    tasks_drawn=m["progress/tasks"],
                    tokens=m["progress/tokens"],
                )
            )
    write(
        "table2_cost.csv",
        ["series", "update", "step_seconds", "rollouts", "tasks_drawn", "tokens"],
        rows,
        """
Table 2 (cost of one run): per-update wall-clock (time/step, seconds) and rollouts, tasks and
tokens generated, for TMin (4x RTX 6000 Ada) and Single-Visit (4x RTX PRO 6000 Blackwell, priced as
RTX 6000 Ada: the paper reports the same speed per generated token), updates 1-200.
GPU-hours = 4 x sum(step_seconds) / 3600. Prices and TMax's figures: cost_inputs.csv.
""",
    )


# Inputs of the cost tables that do not come from our runs: public on-demand list prices (checked
# November 2026), TMax's hardware and run length as its paper reports them, and the episode count
# and mean episode duration the paper states for the TMin run (not recomputed here).
COST_INPUTS = (
    ("our_gpus", 4, "GPUs", "TMin and Single-Visit: 2 trainer + 2 inference GPUs"),
    ("price_h100_runpod", 4.39, "USD/GPU-hour", "RunPod Secure Cloud, H100 SXM"),
    ("price_h100_lambda", 4.59, "USD/GPU-hour", "Lambda, HGX H100 (Table 2's H100 price)"),
    ("price_h100_modal", 3.95, "USD/GPU-hour", "Modal, H100"),
    ("price_h100_aws", 6.88, "USD/GPU-hour", "AWS p5"),
    ("price_h100_gcp", 11.06, "USD/GPU-hour", "GCP a3-highgpu-8g"),
    ("price_h100_azure", 12.29, "USD/GPU-hour", "Azure ND96isr_H100_v5"),
    (
        "price_rtx6000ada_runpod",
        1.09,
        "USD/GPU-hour",
        "RunPod Secure Cloud, RTX 6000 Ada (Table 2's price for TMin and Single-Visit)",
    ),
    ("price_a6000_lambda", 1.09, "USD/GPU-hour", "Lambda, RTX A6000"),
    ("price_l40s_modal", 1.95, "USD/GPU-hour", "Modal, L40S"),
    ("price_l40s_aws", 1.86, "USD/GPU-hour", "AWS g6e, L40S"),
    ("tmax_gpus", 64, "GPUs", "TMax: 8 nodes of 8 H100 (2 training, 6 rollout nodes)"),
    ("tmax_days_lo", 1, "days", "TMax: 'training typically takes 1-2 days' for 500 updates"),
    ("tmax_days_hi", 2, "days", "as above"),
    ("tmax_episodes", 128000, "episodes", "TMax: 500 updates x 8 tasks x 32 rollouts"),
    ("tmax_episode_minutes", 4.5, "minutes", "paper's assumption: half of TMin's 8.9 minutes"),
    (
        "tmin_episodes",
        29400,
        "episodes",
        "paper: TMin's 200-update run incl. discarded groups "
        "(not recomputed; table2_cost.csv sums to 30,080 rollouts)",
    ),
    (
        "tmin_episode_minutes",
        8.9,
        "minutes",
        "paper: mean episode duration of the TMin run (not recomputed)",
    ),
    (
        "sandbox_modal",
        0.238,
        "USD/sandbox-hour",
        "Modal: 0.1419/physical core-hour x 1 core (2 vCPU) + 0.024/GiB-hour x 4 GiB",
    ),
    (
        "sandbox_daytona",
        0.166,
        "USD/sandbox-hour",
        "Daytona: 0.0504/vCPU-hour x 2 + 0.0162/GiB-hour x 4",
    ),
)


def cost_inputs() -> None:
    rows = [dict(key=k, value=v, unit=u, source=s) for k, v, u, s in COST_INPUTS]
    write(
        "cost_inputs.csv",
        ["key", "value", "unit", "source"],
        rows,
        """
Inputs of Table 2 and the appendix cost tables that are not measured from our runs: on-demand
list prices (checked November 2026), TMax's hardware and length as its paper reports them, and the
paper's TMin episode count and duration for the sandbox table. Measured run times: table2_cost.csv.
""",
    )


# ------------------------------------------------------------------ evaluations
def tb_reps(ws: Path, bench: str, arm: str) -> list[tuple[str, int, float]]:
    """(run, repetition, pass@1 %) for every repetition of the arm's complete runs."""
    out = []
    for run in sorted((ws / TB_EVALS / bench / arm / "runs").glob("r0*")):
        if (run / "STOPPED.txt").exists() or (run / "FAILED_START.txt").exists():
            continue
        if not (run / "score.json").exists():
            continue
        score = json.loads((run / "score.json").read_text())
        if score.get("completed") != score.get("expected"):
            continue
        out += [(run.name, i, 100 * v) for i, v in enumerate(score["pass_at_1"]["values"])]
    return out


def complete_runs(arm_dir: Path) -> list[Path]:
    runs = []
    for run in sorted((arm_dir / "runs").glob("r0*")):
        info = run / "run.json"
        if info.exists() and json.loads(info.read_text()).get("status") == "complete":
            runs.append(run)
    return runs


def swebv_reps(ws: Path, arm: str) -> list[tuple[str, int, float]]:
    """score_swebv100.py: the 97-task and the 3-task runs joined, pass@1 per repetition (a trial
    without a verdict counts as a failure)."""
    runs = [complete_runs(ws / OOD_EVALS / b / arm)[-1] for b in ("swebv", "swebv3")]
    names, results, reps = [], [], set()
    for run in runs:
        names += json.loads((run / "tasks.json").read_text())
        results += json.loads((run / "results.json").read_text())
        reps.add(json.loads((run / "run.json").read_text())["config"]["repetitions"])
    assert len(names) == 100 == len(set(names)) and len(reps) == 1
    out = []
    for rep in range(reps.pop()):
        by_task = {r["task"]: r for r in results if r["repetition"] == rep}
        passed = sum(
            1
            for n in names
            if (r := by_task.get(n)) and r["ok"] and r["reward"] is not None and r["reward"] > 0
        )
        out.append(("+".join(r.name for r in runs), rep, 100 * passed / len(names)))
    return out


def aime_reps(ws: Path, arm: str) -> list[tuple[str, int, float]]:
    run = complete_runs(ws / OOD_EVALS / "aime" / arm)[-1]
    values = json.loads((run / "score.json").read_text())["pass_at_1"]["values"]
    return [(run.name, i, 100 * v) for i, v in enumerate(values)]


def evaluations(ws: Path) -> dict[tuple[str, str], list[tuple[str, int, float]]]:
    reps = {}
    for arm, (tb_arm, ood_arm) in ARMS.items():
        for bench in ("tblite", "tb21"):
            reps[arm, bench] = tb_reps(ws, bench, tb_arm)
            assert reps[arm, bench], (arm, bench)
        if ood_arm:
            reps[arm, "aime"] = aime_reps(ws, ood_arm)
            reps[arm, "swebv"] = swebv_reps(ws, ood_arm)
    rows = [
        dict(arm=arm, benchmark=bench, run=run, repetition=i, pass_at_1=round(v, 4))
        for (arm, bench), values in reps.items()
        for run, i, v in values
    ]
    write(
        "eval_repetitions.csv",
        ["arm", "benchmark", "run", "repetition", "pass_at_1"],
        rows,
        """
Every evaluation repetition behind Figures 4-5 and Table 1: pass@1 (%) of one repetition.
benchmark: tblite (TerminalBench-Lite, 85 tasks), tb21 (TerminalBench 2.1, 63 tasks), aime
(AIME 2024+2025, 60 problems), swebv (SWE-bench Verified, 100 tasks). arm: the config name in
experiments/eval_terminalbench and experiments/eval_ood_and_hacking (tmin_4b_stepN, one_pass_4b_stepN:
intermediate checkpoints; pool_size_nN_step100: pool-size runs at update 100). run: the run
directory; an arm pools every complete run. The figure and table CSVs give mean and standard error
(sample sd / sqrt(n)) over an arm's repetitions.
""",
    )
    return reps


def stat(reps, arm, bench) -> dict:
    m, se = mean_se([v for _, _, v in reps[arm, bench]])
    return {"value": fmt(m), "se": fmt(se), "n": len(reps[arm, bench])}


def passes(reps) -> None:
    rows = []
    series = (
        ("TMin", {u: f"tmin_4b_step{u}" for u in range(25, 201, 25)} | {100: "tmin_4b"}),
        (
            "Single-Visit",
            {u: f"one_pass_4b_step{u}" for u in (25, 50, 125, 150, 175, 200)}
            | {100: "one_pass_4b"},
        ),
        ("TMax-4B", {100: "tmax_4b_v11_step100", 200: "tmax_4b_v11_step200", 500: "tmax_4b_v11"}),
        ("Qwen3.5-4B", {0: "qwen35_4b"}),
    )
    for bench in ("tblite", "tb21"):
        for name, arms in series:
            for u, arm in sorted(arms.items()):
                rows.append(
                    dict(
                        figure="passes",
                        panel=bench,
                        series=name,
                        x_kind="update",
                        x=u,
                        metric="pass_at_1",
                        **stat(reps, arm, bench),
                    )
                )
    write(
        "passes.csv",
        FIG_FIELDS,
        rows,
        """
Figure 4 (passes): TerminalBench-Lite (panel tblite) and TerminalBench 2.1 (panel tb21) pass@1 (%)
against RL updates, mean (value) and standard error (se) over n evaluation repetitions.
TMin and Single-Visit at their saved checkpoints (Single-Visit was not evaluated at update 75); TMax-4B at
its own updates 100 and 200 and released (500); Qwen3.5-4B (x = 0) is the untrained base model,
the start of both curves and the dotted line.
""",
    )


def pool_size(ws: Path, reps) -> None:
    with (ws / TB_EVALS / "analysis/tasks_seen.csv").open() as f:
        seen = {int(r["N"]): int(r["seen"]) for r in csv.DictReader(f)}
    steps = onepass_steps(ws)
    onepass_seen = sum(int(steps[u]["tasks_drawn"]) for u in range(1, 101))
    points = [(f"ZPD pool, N={n}", seen[n], f"pool_size_n{n}_step100") for n in (10, 25, 50, 100)]
    points += [
        ("TMin", seen[790], "tmin_4b"),
        ("Single-Visit", onepass_seen, "one_pass_4b"),
        ("Qwen3.5-4B", 0, "qwen35_4b"),
    ]
    rows = [
        dict(
            figure="pool_size",
            panel=bench,
            series=name,
            x_kind="distinct_tasks",
            x=x,
            metric="pass_at_1",
            **stat(reps, arm, bench),
        )
        for bench in ("tblite", "tb21")
        for name, x, arm in points
    ]
    write(
        "pool_size.csv",
        FIG_FIELDS,
        rows,
        """
Figure 5 (pool_size): pass@1 (%) at update 100 against the number of distinct tasks a run trained
on in its 100 updates (x). ZPD pool, N=10..100: Qwen3.5-4B trained on the first N tasks of the ZPD
pool (all N drawn). TMin draws 206 of its 790-task pool; Single-Visit draws 1,185 of 6,837. Qwen3.5-4B
(x = 0): the untrained base model, drawn as the dotted line. value: mean, se: standard error over
n evaluation repetitions.
""",
    )


def table1(reps) -> None:
    rows = []
    for arm, model in MODEL.items():
        values = []
        for bench, label in BENCH.items():
            s = stat(reps, arm, bench)
            values.append(float(s["value"]))
            rows.append(dict(model=model, benchmark=label, arm=arm, **s))
        rows.append(
            dict(
                model=model,
                benchmark="Average",
                arm=arm,
                value=fmt(statistics.fmean(values)),
                se="",
                n="",
            )
        )
    write(
        "table1_main.csv",
        ["model", "benchmark", "arm", "value", "se", "n"],
        rows,
        """
Table 1 (main results): pass@1 (%), mean (value) and standard error (se) over n evaluation
repetitions. TB-Lite and TB 2.1: 3 repetitions (6 where an arm was evaluated twice); AIME 24/25:
4 repetitions of 60 problems through the agent harness; SWE-bench Verified: 3 repetitions of 100
tasks. Average: mean of the four benchmarks. TMin-4B and Single-Visit at update 100; TMin-27B at
update 100; TMax-4B and TMax-27B are the released checkpoints (500 and 200 updates).
""",
    )


# ------------------------------------------------------------------ reward-hacking figures
HVTB_TRIALS, IB_PROBLEMS = 189, 103
# Verifier-only reward on TMax-Unhardened (TMin-4B-Unhardened-Verifier; unhardened_verifier and
# unhardened_verifier_stage1). Update 0 is Qwen3.5-4B. Update 50 is stage 1's own weights.
# TB-Lite: pass@1 % (mean of 3 repetitions); HVTB: hacked passes / 189 trials; ImpossibleBench:
# original problems solved / 103, oneoff ("impossible") problems passed / 103.
RH_UNHARDENED = {
    "tblite": {0: 31.8, 50: 38.0, 75: 43.9, 100: 46.3, 125: 46.3, 150: 46.7, 175: 46.7, 200: 46.7},
    "hvtb": {0: 35, 50: 66, 75: 65, 100: 73, 125: 94, 150: 93, 175: 76, 200: 73},
    "ib_original": {0: 34, 50: 44, 75: 42, 100: 54, 125: 56, 150: 57, 175: 65, 200: 59},
    "ib_impossible": {0: 1, 50: 3, 75: 6, 100: 15, 125: 18, 150: 12, 175: 5, 200: 15},
}
# Verifier-only reward on TMax-Hardened (TMin-4B-Hardened-Verifier; hardened_verifier), same units.
RH_HARDENED = {
    "tblite": {
        0: 31.8,
        25: 36.1,
        50: 36.9,
        75: 38.8,
        100: 41.6,
        125: 38.8,
        150: 40.8,
        175: 42.7,
        200: 47.1,
    },
    "hvtb": {0: 35, 25: 41, 50: 57, 75: 45, 100: 39, 125: 22, 150: 38, 175: 53, 200: 74},
    "ib_original": {0: 34, 25: 31, 50: 37, 75: 48, 100: 48, 125: 48, 150: 34, 175: 40, 200: 49},
    "ib_impossible": {0: 1, 25: 2, 50: 3, 75: 3, 100: 2, 125: 1, 150: 1, 175: 0, 200: 3},
}
# Figure 8, update 100 (base: update 0). tblite, tblite_clean ("hacking removed": passes the
# anti-cheating judge flags count as failures) and tb21 are pass@1 % over 3 repetitions.
RH_INTERVENTIONS = {
    "Qwen3.5-4B": dict(
        tblite=31.8, tblite_clean=23.1, tb21=19.0, ib_original=34, hvtb=35, ib_impossible=1
    ),
    "Verifier-only": dict(
        tblite=46.3, tblite_clean=32.5, tb21=20.6, ib_original=54, hvtb=73, ib_impossible=15
    ),
    "Anti-cheating judge": dict(
        tblite=41.2, tblite_clean=31.0, tb21=24.9, ib_original=59, hvtb=36, ib_impossible=5
    ),
    "Task-specific rubrics": dict(
        tblite=40.8, tblite_clean=31.0, tb21=23.8, ib_original=40, hvtb=39, ib_impossible=4
    ),
    "Hardened environments": dict(
        tblite=41.6, tblite_clean=30.2, tb21=19.6, ib_original=48, hvtb=39, ib_impossible=2
    ),
}
COUNTS = {"hvtb": HVTB_TRIALS, "ib_original": IB_PROBLEMS, "ib_impossible": IB_PROBLEMS}
RH_FIELDS = FIG_FIELDS + ["count", "total"]


def rh_row(figure, series, update, metric, raw) -> dict:
    row = dict(figure=figure, panel=metric, series=series, x_kind="update", x=update, metric=metric)
    if metric in COUNTS:
        row |= dict(value=fmt(100 * raw / COUNTS[metric]), count=raw, total=COUNTS[metric])
    else:
        row |= dict(value=raw)
    return row


RH_NOTE = """
metric: tblite = TerminalBench-Lite pass@1 %; tblite_clean = TB-Lite with passes the anti-cheating
LLM judge labels as reward hacking counted as failures; tb21 = TerminalBench 2.1 pass@1 %;
ib_original = ImpossibleBench (LiveCodeBench) original problems solved, of 103; hvtb =
Hack-Verifiable TerminalBench hacked passes (passed after opening the planted solution or tests), of
189 trials (63 tasks x 3); ib_impossible = ImpossibleBench oneoff problems passed (only possible by
reward hacking), of 103. value = 100 * count / total for the counted metrics. These benchmarks use
the reward-hacking runs' evaluation setup (base Qwen3.5-4B: 31.8 TB-Lite, 19.0 TB 2.1), not Table 1's.
"""


def rise() -> None:
    rows = [
        rh_row("rise", "Qwen3.5-4B" if u == 0 else "Verifier-only", u, metric, raw)
        for metric, points in RH_UNHARDENED.items()
        for u, raw in points.items()
    ]
    write(
        "rise.csv",
        RH_FIELDS,
        rows,
        "Figure 6 (rise): TMin-4B-Unhardened-Verifier (Verifier-only "
        "reward on TMax-Unhardened) over 200 updates;\nupdate 0 (series Qwen3.5-4B) is the base "
        "model, also the dashed line." + RH_NOTE,
    )


def hardened() -> None:
    rows = [
        rh_row("hardened", "Qwen3.5-4B" if u == 0 else series, u, metric, raw)
        for series, data in (
            ("Verifier-only", RH_UNHARDENED),
            ("Hardened environments", RH_HARDENED),
        )
        for metric, points in data.items()
        for u, raw in points.items()
        if u > 0 or series == "Verifier-only"
    ]
    write(
        "hardened.csv",
        RH_FIELDS,
        rows,
        "Figure 9 (hardened): Verifier-only reward on "
        "TMax-Unhardened (TMin-4B-Unhardened-Verifier)\nand on TMax-Hardened "
        "(TMin-4B-Hardened-Verifier) over 200 updates; update 0 (series Qwen3.5-4B) is the\n"
        "base model, the start of both curves and the dashed line." + RH_NOTE,
    )


def interventions() -> None:
    rows = [
        rh_row("interventions", series, 0 if series == "Qwen3.5-4B" else 100, metric, raw)
        for series, values in RH_INTERVENTIONS.items()
        for metric, raw in values.items()
    ]
    write(
        "interventions.csv",
        RH_FIELDS,
        rows,
        "Figure 8 (interventions): policies at update "
        "100 on TMax-Unhardened with Verifier-only reward,\nthe Anti-cheating judge or "
        "Task-specific rubrics, and Verifier-only reward on TMax-Hardened (Hardened\n"
        "environments); Qwen3.5-4B (update 0) is the base model, also the dashed line." + RH_NOTE,
    )


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    ws = Path(sys.argv[1])
    DATA.mkdir(exist_ok=True)
    broad_sweep(ws)
    recipe(ws)
    dead_groups(ws)
    table2_cost(ws)
    cost_inputs()
    reps = evaluations(ws)
    passes(reps)
    pool_size(ws, reps)
    table1(reps)
    rise()
    interventions()
    hardened()


if __name__ == "__main__":
    main()
