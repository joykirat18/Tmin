"""Paper figure: pass@1 against the number of training environments N (the LIMO curve), step 100.

    uv run --no-project --with matplotlib python experiments/eval_terminalbench/plot_limo.py

Styled after the TMax paper's figures: serif type at caption size, no in-plot title, light y grid,
open top/right spines, a shaded band for the SEM, reference models as labelled horizontal lines,
vector PDF. Writes, to workspace/experiments/eval_terminalbench/analysis/:
- limo_pool_size.pdf/.png: both benchmarks side by side (full text width, 6.75 in);
- limo_pool_size_{tblite,tb21}.pdf: one benchmark each (single column, 3.25 in);
- limo_pool_size.csv: every plotted number.

Every point uses the committed evaluation configs (one setup for all). A point pools every
complete repetition of that arm over its runs (runs marked STOPPED or FAILED_START are left out);
the band is mean +/- SEM over those repetitions.

Suggested caption: "Pass@1 of Qwen3.5-4B after 100 RL updates on N TMax v1.1 environments, on
Terminal-Bench Lite (left) and Terminal-Bench 2.1 (right). Shaded: mean +/- s.e. over evaluation
repetitions (3 per run; 6 where an evaluation was repeated). Horizontal lines: the untrained model
and TMax-4B v1.1, evaluated with the same harness and settings."
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator  # noqa: E402

WORKSPACE = Path(
    os.environ.get("TARL_WORKSPACE", Path(__file__).resolve().parents[2] / "workspace")
)
OUT = WORKSPACE / "experiments/eval_terminalbench"
STEP = 100
# N -> arm prefix (evaluated at STEP).
POOLS = {
    10: "pool_size_n10",
    25: "pool_size_n25",
    50: "pool_size_n50",
    100: "pool_size_n100",
    200: "pool_size_n200",
    400: "pool_size_n400",
    790: "tmin_4b",
}
# Reference arm -> (label, colour, line style). Drawn only once evaluated.
REFERENCES = {
    "qwen35_4b": ("Qwen3.5-4B (no RL)", "#7a7a7a", (0, (1.2, 1.6))),
    "tmax_4b_v11_step100": ("TMax-4B v1.1, step 100", "#c4553a", (0, (5, 2, 1, 2))),
    "tmax_4b_v11": ("TMax-4B v1.1 (released)", "#c4553a", (0, (4, 2))),
}
BENCHES = {"tblite": "Terminal-Bench Lite (%)", "tb21": "Terminal-Bench 2.1 (%)"}
OURS = "#2a6fbb"

STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#e3e3e3",
    "grid.linewidth": 0.5,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
}


def repetitions(bench: str, arm: str) -> list[float]:
    """Every complete repetition's pass@1 (%) for an arm, pooled over its usable runs."""
    values: list[float] = []
    for run in sorted((OUT / bench / arm / "runs").glob("r0*")):
        if (run / "STOPPED.txt").exists() or (run / "FAILED_START.txt").exists():
            continue
        score = run / "score.json"
        if not score.exists():
            continue
        data = json.loads(score.read_text())
        if data.get("completed") != data.get("expected"):
            continue
        values += [100 * v for v in data["pass_at_1"]["values"]]
    return values


def mean_sem(values: list[float]) -> tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return mean, sd / math.sqrt(n)


def curve(bench: str) -> list[tuple[int, float, float, int]]:
    rows = []
    for n, prefix in POOLS.items():
        reps = repetitions(bench, f"{prefix}_step{STEP}")
        if reps:
            rows.append((n, *mean_sem(reps), len(reps)))
    return rows


LABEL_BOX = {"boxstyle": "square,pad=0.08", "fc": "white", "ec": "none"}


def value_labels(ax, xs, ys, es, refs: list[float]) -> None:
    """Each point's mean (raw values in the figure), above its SEM band, or
    below it when the space above is taken by a reference line."""
    lo, hi = ax.get_ylim()
    room = 0.09 * (hi - lo)  # roughly a label's height plus its offset
    for x, y, e in zip(xs, ys, es):
        above = y + e
        clash = any(above - 0.01 * (hi - lo) <= r <= above + room for r in refs)
        ax.annotate(
            f"{y:.1f}",
            (x, y - e if clash else above),
            textcoords="offset points",
            xytext=(0, -2.5 if clash else 2.5),
            ha="center",
            va="top" if clash else "bottom",
            fontsize=6.5,
            color=OURS,
            zorder=4,
            bbox=LABEL_BOX,
        )


# Where each reference line is named (on the line itself, with its value):
# (x as an axes fraction, above the line?, split into two lines?). The untrained model is named
# under its line at the right, clear of the curve; the released TMax line sits at the top, named
# above it at the left. TMax's step-100 checkpoint lands where the N=200 band crosses on TB 2.1, so
# it is named in two lines at the right end, below its line, where the space is empty.
REF_PLACES = {
    "qwen35_4b": (0.99, False, False),
    "tmax_4b_v11_step100": (0.99, False, True),
    "tmax_4b_v11": (0.01, True, False),
}


def ref_label(ax, arm: str, label: str, color: str, m: float) -> None:
    x, above, split = REF_PLACES[arm]
    right = x > 0.5
    if split:
        label = label.replace(", ", ",\n")
    ax.annotate(
        f"{label}: {m:.1f}",
        (x, m),
        xycoords=("axes fraction", "data"),
        textcoords="offset points",
        xytext=(0, 1.5 if above else -1.5),
        ha="right" if right else "left",
        va="bottom" if above else "top",
        multialignment="right" if right else "left",
        fontsize=6.5,
        color=color,
        zorder=4,
        bbox=LABEL_BOX,
    )


def row(bench: str, series: str, n: int | str, m: float, s: float, k: int) -> dict:
    return {
        "bench": bench,
        "series": series,
        "N": n,
        "pass_at_1": round(m, 2),
        "sem": round(s, 2),
        "repetitions": k,
    }


def draw_curve(ax, pts: list[tuple[int, float, float, int]]) -> None:
    xs, ys, es = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]
    ax.fill_between(
        xs,
        [y - e for y, e in zip(ys, es)],
        [y + e for y, e in zip(ys, es)],
        color=OURS,
        alpha=0.15,
        lw=0,
        zorder=2,
    )
    ax.plot(
        xs,
        ys,
        color=OURS,
        lw=1.4,
        marker="o",
        ms=3.8,
        mec="white",
        mew=0.6,
        zorder=3,
        label=f"Ours (Qwen3.5-4B, {STEP} RL steps)",
    )


def evaluated_references(bench: str) -> list[tuple]:
    """(arm, label, colour, line style, mean, sem, repetitions) for each reference evaluated."""
    refs = []
    for arm, (label, color, ls) in REFERENCES.items():
        reps = repetitions(bench, arm)
        if reps:
            refs.append((arm, label, color, ls, *mean_sem(reps), len(reps)))
    return refs


def draw_references(ax, bench: str) -> list[dict]:
    """Each evaluated reference as a labelled horizontal line; returns its CSV rows."""
    refs = evaluated_references(bench)
    rows = []
    for arm, label, color, ls, m, s, k in refs:
        rows.append(row(bench, arm, "", m, s, k))
        # Two references within half a point would draw on top of each other (TMax-4B v1.1 scores
        # 44.3 on TB-Lite at both step 100 and release): draw one line with a combined label.
        twin = any(r[0] != arm and abs(r[4] - m) < 0.5 for r in refs)
        if twin and arm.endswith("step100"):
            continue
        ax.axhline(m, color=color, lw=0.9, ls=ls, zorder=1)
        ref_label(ax, arm, "TMax-4B v1.1 (step 100 and released)" if twin else label, color, m)
    return rows


def format_axes(ax, bench: str) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(list(POOLS)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(n) for n in POOLS])
    ax.set_xlim(min(POOLS) / 1.25, max(POOLS) * 1.25)
    ax.margins(y=0.14)  # room for the labels above the top and bottom reference lines
    # Whole-number ticks: a rounding formatter on 2.5-point ticks mislabels them (42.5 shown as 42).
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_xlabel("Number of training environments $N$")
    ax.set_ylabel(BENCHES[bench])


def draw(ax, bench: str) -> list[dict]:
    pts = curve(bench)
    draw_curve(ax, pts)
    ref_rows = draw_references(ax, bench)
    format_axes(ax, bench)
    # Value labels last: they need the final y-limits to judge clashes with the reference lines.
    value_labels(
        ax,
        [p[0] for p in pts],
        [p[1] for p in pts],
        [p[2] for p in pts],
        [r["pass_at_1"] for r in ref_rows],
    )
    return [row(bench, "ours", n, m, s, k) for n, m, s, k in pts] + ref_rows


def main() -> None:
    plt.rcParams.update(STYLE)
    dest = OUT / "analysis"
    dest.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.3))
    rows: list[dict] = []
    for ax, bench in zip(axes, BENCHES):
        rows += draw(ax, bench)
    # Only our curve needs a legend entry; the reference lines are named on the plot.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        frameon=False,
        bbox_to_anchor=(0.5, 0.98),
        handlelength=2.4,
    )
    fig.tight_layout(w_pad=2.0)
    fig.savefig(dest / "limo_pool_size.pdf")
    fig.savefig(dest / "limo_pool_size.png", dpi=300)
    plt.close(fig)

    for bench in BENCHES:
        fig, ax = plt.subplots(figsize=(3.25, 2.3))
        draw(ax, bench)
        # Above the axes, as in the two-panel figure: inside, it sits on the untrained model's label.
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=2.4)
        fig.tight_layout()
        fig.savefig(dest / f"limo_pool_size_{bench}.pdf")
        plt.close(fig)

    with (dest / "limo_pool_size.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)
    print(dest / "limo_pool_size.pdf")


if __name__ == "__main__":
    main()
