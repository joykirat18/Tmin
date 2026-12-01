"""Paper figure (Section 4, fig:passes): a small pool (our recipe) against one pass over a large one.

    uv run --no-project --with matplotlib python experiments/eval_terminalbench/fig_passes.py

Score against RL updates on TerminalBench-Lite (left) and TerminalBench 2.1 (right):
- our recipe on the 790-environment pool (evaluated every 25 updates to 200);
- one pass over the 6,837 validated TMax v1.1 environments (One-Pass-4B, updates 25, 50 and 100);
- horizontal references: untrained Qwen3.5-4B and the released TMax-4B v1.1, each pooled over every
  complete evaluation repetition (six for TMax-4B v1.1, which was evaluated twice).
Each point is the mean over evaluation repetitions with one standard error. Every number comes from
the committed tblite/tb21 configs, as elsewhere in the paper.

Styled with the figures4papers skill (f4p_style.py). Writes fig_passes.{pdf,png} to analysis/.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from f4p_style import BASE, ERRORBAR, LINE, MARKER, ONEPASS, OURS, STYLE, TMAX  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from plot_limo import BENCHES, LABEL_BOX, OUT, mean_sem, repetitions  # noqa: E402

SERIES = {  # key -> (label, colour, marker, {update: arm})
    "pool": (
        "Pool of 790 environments (ours)",
        OURS,
        "o",
        {s: f"tmin_4b_step{s}" for s in (25, 50, 75, 100, 125, 150, 175, 200)},
    ),
    "onepass": (
        "One pass over 6,837 environments",
        ONEPASS,
        "s",
        {s: f"one_pass_4b_step{s}" for s in (25, 50, 100)},
    ),
}
REFERENCES = {  # arm -> (label, colour, line style)
    "tmax_4b_v11": ("TMax-4B v1.1", TMAX, (0, (5, 2))),
    "qwen35_4b": ("Qwen3.5-4B", BASE, (0, (1.5, 1.5))),
}
# TMax-4B v1.1's own checkpoints at updates 100 and 200 (branches step-0100, step-0200).
# Drawn DODGE updates to the right so a diamond does not sit on our points.
TMAX_STEPS = {100: "tmax_4b_v11_step100", 200: "tmax_4b_v11_step200"}
DODGE = 4
# Value labels: ours above each point, one pass below (the curves run close), offset in points.
LABEL_SIDE = {"pool": (5, "bottom"), "onepass": (-5, "top")}
# Only the updates the text compares carry a number; labelling every point cluttered the panels.
LABEL_AT = {100, 200}


def points(bench: str, arms: dict[int, str], base: float) -> list[tuple[int, float, float]]:
    """(update, mean, s.e.), starting from the untrained model at update 0."""
    pts = [(0, base, 0.0)]
    for update, arm in arms.items():
        reps = repetitions(bench, arm)
        if reps:
            pts.append((update, *mean_sem(reps)))
    return pts


def draw_series(ax, bench: str, key: str, base: float) -> None:
    _, color, marker, arms = SERIES[key]
    pts = points(bench, arms, base)
    xs, ys, es = zip(*pts)
    ax.plot(xs, ys, color=color, lw=LINE, zorder=3)
    ax.errorbar(xs[1:], ys[1:], yerr=es[1:], fmt=marker, ms=MARKER, color=color, mec="white",
                mew=0.8, zorder=4, **ERRORBAR)  # fmt: skip
    dy, va = LABEL_SIDE[key]
    for x, y, e in (p for p in pts[1:] if p[0] in LABEL_AT):
        ax.annotate(f"{y:.1f}", (x, y + e if dy > 0 else y - e), textcoords="offset points",
                    xytext=(0, dy - (1 if dy > 0 else -1) * 3), ha="center", va=va, fontsize=7,
                    color=color, bbox=LABEL_BOX, zorder=5)  # fmt: skip


def draw_tmax_steps(ax, bench: str) -> None:
    """TMax-4B v1.1 at its own updates 100 and 200: diamonds joined by a thin line, scores to the right."""
    pts = [(x + DODGE, *mean_sem(repetitions(bench, arm))) for x, arm in TMAX_STEPS.items()]
    xs, ys, es = zip(*pts)
    ax.plot(xs, ys, color=TMAX, lw=1.0, alpha=0.7, zorder=3)
    ax.errorbar(xs, ys, yerr=es, fmt="D", ms=MARKER, color=TMAX, mec="white", mew=0.8, zorder=4,
                **ERRORBAR)  # fmt: skip
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(5, 0), ha="left",
                    va="center", fontsize=7, color=TMAX, bbox=LABEL_BOX, zorder=5)  # fmt: skip


def draw_references(ax, bench: str) -> float:
    """Horizontal reference lines, named in the shared legend; returns the base model's score."""
    base = 0.0
    for arm, (_, color, style) in REFERENCES.items():
        m, _ = mean_sem(repetitions(bench, arm))
        base = m if arm == "qwen35_4b" else base
        ax.axhline(m, color=color, lw=1.3, ls=style, zorder=1)
        # The score at the line's right end, just above it: no data point sits in that corner.
        ax.annotate(f"{m:.1f}", (1.0, m), xycoords=("axes fraction", "data"),
                    textcoords="offset points", xytext=(-1, 1.5), ha="right", va="bottom",
                    fontsize=7, color=color, bbox=LABEL_BOX, zorder=5)  # fmt: skip
    return base


def draw(ax, bench: str) -> None:
    base = draw_references(ax, bench)
    for key in SERIES:
        draw_series(ax, bench, key, base)
    draw_tmax_steps(ax, bench)
    ax.set_xlim(-5, 225)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.margins(y=0.12)
    ax.set_xlabel("RL training updates")
    ax.set_ylabel(BENCHES[bench].replace("Terminal-Bench", "TerminalBench"))


def main() -> None:
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.5))
    for ax, bench in zip(axes, BENCHES):
        draw(ax, bench)
    handles = (
        [
            Line2D([], [], color=c, lw=LINE, marker=m, ms=MARKER, mec="white", label=lab)
            for lab, c, m, _ in SERIES.values()
        ]
        + [
            Line2D(
                [],
                [],
                color=TMAX,
                lw=1.0,
                marker="D",
                ms=MARKER,
                mec="white",
                label="TMax-4B v1.1 at updates 100 and 200",
            ),  # fmt: skip
        ]
        + [
            Line2D([], [], color=c, lw=1.3, ls=style, label=lab)
            for lab, c, style in (
                ("TMax-4B v1.1 (released, 500 updates)", TMAX, REFERENCES["tmax_4b_v11"][2]),
                ("Qwen3.5-4B (no RL)", BASE, REFERENCES["qwen35_4b"][2]),
            )
        ]
    )
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.97),
               handlelength=1.8, columnspacing=2.0)  # fmt: skip
    fig.tight_layout(w_pad=3.0)
    dest = OUT / "analysis"
    fig.savefig(dest / "fig_passes.pdf")
    fig.savefig(dest / "fig_passes.png", dpi=300)
    plt.close(fig)
    print(dest / "fig_passes.pdf")


if __name__ == "__main__":
    main()
