"""Paper Table 1: the cost of one run, ours against TMax, at Lambda on-demand GPU prices.

    python experiments/eval_terminalbench/make_cost_table.py

Ours, from analysis/run_costs.csv (run_costs.py: the 790-pool run's per-update wall-clock and
rollouts). TMax, from its paper (arXiv 2606.23321): 2 training + 6 inference H100 nodes (64 GPUs),
"training typically takes 1-2 days", 500 steps of 8 prompts x 32 rollouts, with dead groups refilled
by active sampling, so about 13-18 prompts drawn per step (see plot_limo_seen.py).

Prices: lambda.com/pricing, on-demand per GPU-hour, effective 2026-11-16: HGX H100 (8x) $4.59; RTX
A6000 $1.09. Lambda lists no RTX 6000 Ada, the GPU of the 790-pool run, so it is priced as an A6000
(same 48 GB class). Writes analysis/cost_table.{md,tex}.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

WORKSPACE = Path(
    os.environ.get("TARL_WORKSPACE", Path(__file__).resolve().parents[2] / "workspace")
)
ANALYSIS = WORKSPACE / "experiments/eval_terminalbench/analysis"
H100, A6000 = 4.59, 1.09  # $ per GPU-hour
OUR_GPUS = 4
TMAX_GPUS, TMAX_DAYS = 64, (1, 2)
TMAX_DRAWS = (13, 18)  # prompts drawn per step, 32 rollouts each
SCREEN_GPU_HOURS = 81  # 4B ZPD screen: ~27 h on 3 A6000s (zpd_screen_4b)


def ours(upto: int) -> tuple[float, int] | None:
    with (ANALYSIS / "run_costs.csv").open() as f:
        rows = [
            r for r in csv.DictReader(f) if r["series"] == "pool790" and int(r["update"]) <= upto
        ]
    if len(rows) < upto:
        return None
    return sum(float(r["step"]) for r in rows) / 3600, sum(int(r["rollouts"]) for r in rows)


def money(lo: float, hi: float | None = None) -> str:
    return f"${lo:,.0f}" if hi is None else f"${lo:,.0f}-{hi:,.0f}"


def table() -> list[list[str]]:
    rows = []
    for upto in (100, 200):
        got = ours(upto)
        if got:
            hours, rollouts = got
            gh = hours * OUR_GPUS
            rows.append(
                [
                    f"Ours, {upto} updates",
                    "4x RTX 6000 Ada",
                    f"{hours / 24:.1f} days",
                    f"{gh:,.0f}",
                    f"{rollouts / 1000:.1f}k",
                    money(gh * A6000),
                ]
            )
    rows.append(
        [
            "Ours, pool screening (once)",
            "3x RTX A6000",
            "1.1 days",
            f"{SCREEN_GPU_HOURS}",
            "-",
            money(SCREEN_GPU_HOURS * A6000),
        ]
    )
    for steps in (100, 500):
        frac = steps / 500
        lo, hi = (TMAX_GPUS * d * 24 * frac for d in TMAX_DAYS)
        r_lo, r_hi = (steps * d * 32 / 1000 for d in TMAX_DRAWS)
        rows.append(
            [
                f"TMax, {steps} steps",
                "64x H100",
                f"{TMAX_DAYS[0] * frac:.1f}-{TMAX_DAYS[1] * frac:.1f} days",
                f"{lo:,.0f}-{hi:,.0f}",
                f"{r_lo:.0f}k-{r_hi:.0f}k",
                money(lo * H100, hi * H100),
            ]
        )
    return rows


HEAD = ["One run", "Hardware", "Wall-clock", "GPU-hours", "Rollouts", "Cost"]


def main() -> None:
    rows = table()
    md = ["| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    (ANALYSIS / "cost_table.md").write_text("\n".join(md) + "\n")
    tex = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule", " & ".join(HEAD) + r" \\", r"\midrule"]
    tex += [
        " & ".join(c.replace("$", r"\$").replace("x ", r"$\times$ ") for c in r) + r" \\"
        for r in rows
    ]
    tex += [r"\bottomrule", r"\end{tabular}"]
    (ANALYSIS / "cost_table.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
