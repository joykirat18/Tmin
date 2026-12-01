"""Paper figure: pass@1 against RL training updates (the paper's "multiple passes over a small pool
against one pass over a large pool" figure).

    uv run --no-project --with matplotlib python experiments/eval_terminalbench/plot_training_curve.py

Styled like plot_limo_seen.py. Every series starts from the untrained Qwen3.5-4B at
update 0 and draws only the checkpoints evaluated so far, so rerunning after each evaluation
updates the figure:
- Ours, 790-environment pool (TMin-4B; tmin_4b_step{N}): updates 25-200.
- Ours, one pass over the 6,837 validated v1.1 environments, no adaptive sampling (One-Pass-4B,
  one_pass_4b_step{N}): updates 25-100, once evaluated.
- TMax-4B v1.1 at its steps 100 and 500 (the released checkpoint). TMax's update is a batch of 8
  prompts x 32 rollouts, ours 8 x 16, so the x axis counts updates, not rollouts.

Writes training_curve.pdf/.png (both benchmarks, 6.75 in) and training_curve_{tblite,tb21}.pdf
(3.25 in) to workspace/experiments/eval_terminalbench/analysis/.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, MaxNLocator
from plot_limo import BENCHES, LABEL_BOX, OURS, OUT, STYLE, mean_sem, repetitions

TMAX = "#c4553a"
BASE = "#7a7a7a"
ONEPASS = "#8fb8de"  # a lighter blue: ours too, the other recipe
STEPS = (25, 50, 75, 100, 125, 150, 175, 200)
# series -> (legend label, colour, marker, arm for each update)
SERIES = {
    "pool": (
        "Ours: 790-environment pool, adaptive rotation",
        OURS,
        "o",
        {s: f"tmin_4b_step{s}" for s in STEPS},
    ),
    "onepass": (
        "Ours: one pass over 6,837 environments",
        ONEPASS,
        "s",
        {s: f"one_pass_4b_step{s}" for s in STEPS[:4]},
    ),
    "tmax": (
        "TMax-4B v1.1 (8 x 32 rollouts per update)",
        TMAX,
        "D",
        {100: "tmax_4b_v11_step100", 200: "tmax_4b_v11_step200", 500: "tmax_4b_v11"},
    ),
}


def points(bench: str, arms: dict[int, str]) -> list[tuple[int, float, float]]:
    """(update, mean, sem) for the untrained model at 0 and every evaluated checkpoint."""
    base = repetitions(bench, "qwen35_4b")
    rows = [(0, *mean_sem(base))] if base else []
    for update, arm in sorted(arms.items()):
        reps = repetitions(bench, arm)
        if reps:
            rows.append((update, *mean_sem(reps)))
    return rows


MAIN_X = (-10, 215)  # our runs: updates 0-200
TAIL_X = (485, 515)  # TMax's released checkpoint at update 500, past an axis break


# Where each series' value labels go: the pool run above its error bars, the one-pass run below
# its own (it runs just under the pool run), TMax to the right of its markers, so none collide.
PLACE = {
    "above": lambda y, e: (y + e, (0, 2.5), "center", "bottom"),
    "below": lambda y, e: (y - e, (0, -2.5), "center", "top"),
    "right": lambda y, e: (y, (5, 0), "left", "center"),
}
SERIES_PLACE = {"pool": "above", "onepass": "below", "tmax": "right"}


def draw_series(axes, bench: str, key: str) -> bool:
    """One series on both halves of the broken axis, labelled where SERIES_PLACE says."""
    label, color, marker, arms = SERIES[key]
    pts = points(bench, arms)
    if len(pts) < 2:  # only the untrained model: nothing of this series evaluated yet
        return False
    xs, ys, es = zip(*pts)
    place = PLACE[SERIES_PLACE.get(key, "above")]
    for ax in axes:
        ax.plot(xs, ys, color=color, lw=1.2, alpha=0.8, zorder=2, ls="--" if key == "tmax" else "-")
        ax.errorbar(
            xs[1:],
            ys[1:],
            yerr=es[1:],
            fmt=marker,
            ms=3.6,
            color=color,
            mec="white",
            mew=0.6,
            elinewidth=0.8,
            capsize=1.5,
            zorder=3,
        )
        for x, y, e in pts[1:]:
            anchor, offset, ha, va = place(y, e)
            ax.annotate(
                f"{y:.1f}",
                (x, anchor),
                textcoords="offset points",
                xytext=offset,
                ha=ha,
                va=va,
                fontsize=6,
                color=color,
                zorder=4,
                bbox=LABEL_BOX,
            )
    return True


def draw_base(axes, bench: str) -> None:
    reps = repetitions(bench, "qwen35_4b")
    if not reps:
        return
    m, _ = mean_sem(reps)
    for ax in axes:
        ax.axhline(m, color=BASE, lw=0.9, ls=(0, (1.2, 1.6)), zorder=1)
    main = axes[0]
    main.plot([0], [m], "o", ms=3.6, color=BASE, mec="white", mew=0.6, zorder=3)
    main.annotate(
        f"Qwen3.5-4B (no RL): {m:.1f}",
        (0.98, m),
        xycoords=("axes fraction", "data"),
        textcoords="offset points",
        xytext=(0, -1.5),
        ha="right",
        va="top",
        fontsize=6.5,
        color=BASE,
        zorder=4,
        bbox=LABEL_BOX,
    )


def break_axes(main, tail) -> None:
    """Join the two halves with the usual pair of slashes on the x axis."""
    tail.spines["left"].set_visible(False)
    tail.tick_params(axis="y", left=False, labelleft=False)
    kw = {"transform": main.transAxes, "color": "black", "clip_on": False, "lw": 0.6}
    main.plot([0.985, 1.015], [-0.03, 0.03], **kw)
    kw["transform"] = tail.transAxes
    tail.plot([-0.12, 0.12], [-0.03, 0.03], **kw)


def draw(main, tail, bench: str) -> list[str]:
    axes = (main, tail)
    drawn = [key for key in SERIES if draw_series(axes, bench, key)]
    draw_base(axes, bench)
    main.set_xlim(*MAIN_X)
    tail.set_xlim(*TAIL_X)
    main.xaxis.set_major_locator(FixedLocator([0, 50, 100, 150, 200]))
    tail.xaxis.set_major_locator(FixedLocator([500]))
    main.margins(y=0.16)
    main.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    break_axes(main, tail)
    main.set_xlabel("RL training updates")
    main.xaxis.set_label_coords(0.58, -0.17)  # centred under both halves
    main.set_ylabel(BENCHES[bench])
    return drawn


def legend_handles(keys: list[str]) -> list:
    return [
        plt.Line2D(
            [],
            [],
            color=SERIES[k][1],
            marker=SERIES[k][2],
            mec="white",
            lw=1.2,
            ls="--" if k == "tmax" else "-",
            label=SERIES[k][0],
        )
        for k in SERIES
        if k in keys
    ]


def pair(fig, spec) -> tuple:
    main = fig.add_subplot(spec[0])
    return main, fig.add_subplot(spec[1], sharey=main)


def main() -> None:
    plt.rcParams.update(STYLE)
    dest = OUT / "analysis"
    fig = plt.figure(figsize=(6.75, 2.5))
    grid = fig.add_gridspec(1, 5, width_ratios=[6, 1, 1.4, 6, 1], wspace=0.08)
    drawn: set[str] = set()
    for (a, b), bench in zip(((0, 1), (3, 4)), BENCHES):
        drawn |= set(draw(*pair(fig, (grid[a], grid[b])), bench))
    keys = sorted(drawn, key=list(SERIES).index)
    fig.legend(
        handles=legend_handles(keys),
        loc="lower center",
        ncol=len(keys),
        frameon=False,
        bbox_to_anchor=(0.5, 0.98),
        handlelength=2.0,
    )
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.2, top=0.9)
    fig.savefig(dest / "training_curve.pdf")
    fig.savefig(dest / "training_curve.png", dpi=300)
    plt.close(fig)
    for bench in BENCHES:
        fig = plt.figure(figsize=(3.25, 2.5))
        grid = fig.add_gridspec(1, 2, width_ratios=[6, 1], wspace=0.08)
        main_ax, tail = pair(fig, (grid[0], grid[1]))
        keys = draw(main_ax, tail, bench)
        fig.legend(
            handles=legend_handles(keys),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.97),
            frameon=False,
            handlelength=2.0,
            fontsize=6,
        )
        fig.subplots_adjust(left=0.15, right=0.98, bottom=0.2, top=0.82)
        fig.savefig(dest / f"training_curve_{bench}.pdf")
        plt.close(fig)
    print(dest / "training_curve.pdf")


if __name__ == "__main__":
    main()
