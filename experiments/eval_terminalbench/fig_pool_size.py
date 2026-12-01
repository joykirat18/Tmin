"""Paper figure (Section 4, fig:pool-size): capability at update 100 against the unique tasks seen.

    uv run --no-project --with matplotlib python experiments/eval_terminalbench/fig_pool_size.py

The x axis is the number of distinct tasks a run drew in its 100 updates (analysis/tasks_seen.csv,
from each run's sampler state at update 100), not the number of environments in the pool. Pools of 10-100 environments draw every task; pools of 200, 400
and 790 each draw only about 200 (194, 199, 206), so their three points sit together. The one-pass run
draws 1,185 distinct tasks in 100 updates and is shown for comparison.

- Line: pools of 10, 25, 50 and 100 environments, then the 790-environment pool (ours). The pools of
  200 and 400 environments see about as many tasks as the 790 pool and are left out of the figure;
  the text reports them.
- Square: one pass over 6,837 environments.
- Horizontal references: untrained Qwen3.5-4B and the released TMax-4B v1.1, scores labelled.
Each point is the mean over evaluation repetitions with one standard error. Styled with the
figures4papers skill (f4p_style.py). Writes fig_pool_size.{pdf,png} to analysis/.
"""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from f4p_style import BASE, ERRORBAR, LINE, MARKER, ONEPASS, OURS, STYLE, TMAX  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator  # noqa: E402
from plot_limo import BENCHES, LABEL_BOX, OUT, POOLS, mean_sem, repetitions  # noqa: E402

# TMax-4B v1.1 at its own update 100 (branch step-0100), as a horizontal line: its tasks seen would
# only be an estimate.
REFERENCES = {  # arm -> (legend label, colour, line style)
    "tmax_4b_v11_step100": ("TMax-4B v1.1 after 100 updates", TMAX, (0, (5, 2))),
    "qwen35_4b": ("Qwen3.5-4B (no RL)", BASE, (0, (1.5, 1.5))),
}
ON_LINE = (10, 25, 50, 100, 790)  # pools drawn; 200 and 400 are left out
ONEPASS_ARM, ONEPASS_SEEN = "one_pass_4b_step100", 1185
XTICKS = [10, 25, 50, 100, 200, 500, 1000]


def seen() -> dict[int, int]:
    with (OUT / "analysis/tasks_seen.csv").open() as f:
        return {int(r["N"]): int(r["seen"]) for r in csv.DictReader(f)}


def pool_points(bench: str) -> dict[int, tuple[int, float, float]]:
    """N -> (tasks seen, mean, s.e.) at update 100."""
    s, out = seen(), {}
    for n, prefix in POOLS.items():
        reps = repetitions(bench, f"{prefix}_step100")
        if reps and n in s:
            out[n] = (s[n], *mean_sem(reps))
    return out


def label(ax, x, y, e, color, above=True) -> None:
    ax.annotate(f"{y:.1f}", (x, y + e if above else y - e), textcoords="offset points",
                xytext=(0, 3 if above else -3), ha="center", va="bottom" if above else "top",
                fontsize=7, color=color, bbox=LABEL_BOX, zorder=5)  # fmt: skip


def draw_references(ax, bench: str) -> None:
    for arm, (_, color, style) in REFERENCES.items():
        m, _ = mean_sem(repetitions(bench, arm))
        ax.axhline(m, color=color, lw=1.3, ls=style, zorder=1)
        # Labelled at about 420 tasks seen: the gap between the ~200 cluster and the one-pass point.
        ax.annotate(f"{m:.1f}", (420, m), textcoords="offset points", xytext=(0, 1.5), ha="center",
                    va="bottom", fontsize=7, color=color, bbox=LABEL_BOX, zorder=5)  # fmt: skip


def draw(ax, bench: str) -> None:
    draw_references(ax, bench)
    pts = pool_points(bench)
    line = [pts[n] for n in ON_LINE if n in pts]
    xs, ys, es = zip(*line)
    ax.plot(xs, ys, color=OURS, lw=LINE, zorder=3)
    ax.errorbar(xs, ys, yerr=es, fmt="o", ms=MARKER, color=OURS, mec="white", mew=0.8, zorder=4,
                **ERRORBAR)  # fmt: skip
    for x, y, e in line:
        label(ax, x, y, e, OURS)
    m, s = mean_sem(repetitions(bench, ONEPASS_ARM))
    ax.errorbar([ONEPASS_SEEN], [m], yerr=[s], fmt="s", ms=MARKER, color=ONEPASS, mec="white",
                mew=0.8, zorder=4, **ERRORBAR)  # fmt: skip
    label(ax, ONEPASS_SEEN, m, s, ONEPASS)  # above: below it would meet the base line's label
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(XTICKS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:,}" for t in XTICKS])
    ax.set_xlim(7.5, 1800)
    ax.margins(y=0.15)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.set_xlabel("Unique tasks seen in 100 updates")
    ax.set_ylabel(BENCHES[bench].replace("Terminal-Bench", "TerminalBench"))


def main() -> None:
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.5))
    for ax, bench in zip(axes, BENCHES):
        draw(ax, bench)
    handles = [
        Line2D(
            [],
            [],
            color=OURS,
            lw=LINE,
            marker="o",
            ms=MARKER,
            mec="white",
            label="Pool of 10, 25, 50, 100 or 790 envs, after 100 updates",
        ),  # fmt: skip
        Line2D(
            [],
            [],
            color=ONEPASS,
            lw=0,
            marker="s",
            ms=MARKER,
            mec="white",
            label="One pass over 6,837 envs, after 100 updates",
        ),  # fmt: skip
        *(Line2D([], [], color=c, lw=1.3, ls=s, label=lab) for lab, c, s in REFERENCES.values()),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.97),
               handlelength=1.8, columnspacing=1.4)  # fmt: skip
    fig.tight_layout(w_pad=3.0)
    dest = OUT / "analysis"
    fig.savefig(dest / "fig_pool_size.pdf")
    fig.savefig(dest / "fig_pool_size.png", dpi=300)
    plt.close(fig)
    print(dest / "fig_pool_size.pdf")


if __name__ == "__main__":
    main()
