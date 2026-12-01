"""Paper figure: pass@1 against the number of unique training tasks the model saw (step 100).

    uv run --no-project --with matplotlib python experiments/eval_terminalbench/plot_limo_seen.py

User, 2026-11-11: put the unique tasks seen by the model on the x axis, not the pool size, and place
TMax by how many tasks its training would have seen, at step 500, its best checkpoint.

- Ours: tasks with at least one rollout group by step 100, from each run's pool state
  (tasks_seen.py -> analysis/tasks_seen.csv). The 64-task active set turns over only about 200
  tasks in 100 updates, so the pools of 200, 400 and 790 all land near 200.
- TMax-4B v1.1: an estimate from the TMax paper (arXiv 2606.23321). A step trains on 8 prompts x 32
  rollouts (Table 13), drops groups whose rollouts all score the same, and uses active sampling to
  keep drawing until 8 live groups fill the batch, so the tasks drawn per step are about
  8 / (1 - all-zero share - all-pass share). The paper puts all-zero at about 40% of drawn prompts
  ("roughly 40%"; App. E.4, "5-7" all-zero groups a step, the 9B model "can still find solutions
  for roughly 60% of sampled prompts") and shows the all-pass count growing over training without
  a number (Fig. 10). With all-pass at 0-15% that is 13-18 tasks a step: 1,300-1,800 by step 100
  and 6,500-9,000 by step 500, if Tmax-13k (13,565 tasks) is walked without replacement. The paper
  does not say; drawn with replacement, 7,000 draws would see about 5,500 unique tasks. These are
  the 9B model's rates; the weaker 4B fails more often, which raises the draws. Markers at 1,500
  and 7,500; horizontal bars 1,300-1,800 and 5,500-9,000.
- The untrained model is a horizontal line.

Suggested caption: "Pass@1 against the number of unique training tasks seen. Blue: Qwen3.5-4B after
100 RL updates on pools of 25, 50, 100 and 790 TMax v1.1 environments; up to 100 environments the
whole pool is seen, while the 790-environment pool yields only 206 unique tasks in 100 updates.
Red: TMax-4B v1.1 at steps 100 and 500, placed at the number of tasks its recipe would have drawn
(horizontal bars: the range of that estimate). Error bars: s.e. over evaluation repetitions."

Writes limo_tasks_seen.pdf/.png (both benchmarks, 6.75 in) and limo_tasks_seen_{tblite,tb21}.pdf
(3.25 in) to workspace/experiments/eval_terminalbench/analysis/.
"""

from __future__ import annotations

import csv

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator
from plot_limo import (
    BENCHES,
    LABEL_BOX,
    OURS,
    OUT,
    POOLS,
    STEP,
    STYLE,
    mean_sem,
    repetitions,
)

TMAX = "#c4553a"
BASE = "#7a7a7a"
# arm -> (label, estimated tasks seen, (low, high)); see the module docstring for the derivation.
TMAX_POINTS = {
    "tmax_4b_v11_step100": ("TMax-4B v1.1, step 100", 1500, (1300, 1800)),
    "tmax_4b_v11": ("TMax-4B v1.1, step 500\n(released)", 7500, (5500, 9000)),
}
XTICKS = [10, 25, 50, 100, 200, 500, 1000, 2000, 10000]
# Pools left off this figure. Their numbers stay
# in analysis/limo_pool_size.csv and tasks_seen.csv.
OMIT = {200}


def seen() -> dict[int, int]:
    with (OUT / "analysis/tasks_seen.csv").open() as f:
        return {int(r["N"]): int(r["seen"]) for r in csv.DictReader(f)}


def ours(bench: str) -> list[tuple[int, int, float, float]]:
    """(tasks seen, N, mean, sem) for every evaluated pool, sorted by tasks seen."""
    tasks = seen()
    rows = []
    for n, prefix in POOLS.items():
        reps = repetitions(bench, f"{prefix}_step{STEP}")
        if reps and n in tasks and n not in OMIT:
            rows.append((tasks[n], n, *mean_sem(reps)))
    return sorted(rows)


CLUSTER = 150  # pools that saw at least this many tasks all land near 200 (see the docstring)


def draw_ours(ax, pts) -> None:
    xs, ys, es = [p[0] for p in pts], [p[2] for p in pts], [p[3] for p in pts]
    # The line runs through the pools that were used up (N = tasks seen) and on to the full 790 pool
    # The other large pools land within a few tasks of the 790 one, and a line
    # through them too would draw a near-vertical jump that is noise, so they stay markers only.
    line = [p for p in pts if p[0] < CLUSTER or p[1] == max(POOLS)]
    ax.plot([p[0] for p in line], [p[2] for p in line], color=OURS, lw=1.2, zorder=2, alpha=0.7)
    ax.errorbar(
        xs,
        ys,
        yerr=es,
        fmt="o",
        ms=3.8,
        color=OURS,
        mec="white",
        mew=0.6,
        elinewidth=0.8,
        capsize=1.5,
        zorder=3,
    )
    # Scores only: the pool size is not printed on the points; the caption says
    # that pools above 100 are only partly seen.
    for x, _, y, e in pts:
        if x < CLUSTER:  # above the error bar
            ax.annotate(
                f"{y:.1f}",
                (x, y + e),
                textcoords="offset points",
                xytext=(0, 2.5),
                ha="center",
                va="bottom",
                fontsize=6,
                color=OURS,
                zorder=4,
                bbox=LABEL_BOX,
            )
        else:  # beside the point, so the near-coincident pools don't stack labels
            ax.annotate(
                f"{y:.1f}",
                (x, y),
                textcoords="offset points",
                xytext=(6, 0),
                ha="left",
                va="center",
                fontsize=6,
                color=OURS,
                zorder=4,
                bbox=LABEL_BOX,
            )


def draw_tmax(ax, bench: str) -> None:
    """Each TMax checkpoint as a marker with its tasks-seen range, named to its right (the legend
    says it is TMax-4B v1.1, so the label only gives the checkpoint and the score)."""
    for arm, (label, x, (lo, hi)) in TMAX_POINTS.items():
        reps = repetitions(bench, arm)
        if not reps:
            continue
        m, s = mean_sem(reps)
        ax.errorbar(
            [x],
            [m],
            yerr=[s],
            xerr=[[x - lo], [hi - x]],
            fmt="D",
            ms=3.6,
            color=TMAX,
            mec="white",
            mew=0.6,
            elinewidth=0.8,
            capsize=1.5,
            zorder=3,
        )
        when = label.partition(", ")[2]
        ax.annotate(
            f"{when}\n{m:.1f}",
            (hi, m),
            textcoords="offset points",
            xytext=(4, 0),
            ha="left",
            va="center",
            fontsize=6,
            color=TMAX,
            zorder=4,
            bbox=LABEL_BOX,
            linespacing=0.95,
        )


def draw_base(ax, bench: str) -> float | None:
    reps = repetitions(bench, "qwen35_4b")
    if not reps:
        return None
    m, _ = mean_sem(reps)
    ax.axhline(m, color=BASE, lw=0.9, ls=(0, (1.2, 1.6)), zorder=1)
    ax.annotate(
        f"Qwen3.5-4B (no RL): {m:.1f}",
        (0.01, m),
        xycoords=("axes fraction", "data"),
        textcoords="offset points",
        xytext=(0, -1.5),
        ha="left",
        va="top",
        fontsize=6.5,
        color=BASE,
        zorder=4,
        bbox=LABEL_BOX,
    )
    return m


def format_axes(ax, bench: str) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(XTICKS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:,}" for t in XTICKS])
    ax.set_xlim(7.5, 30000)  # room right of the released TMax for its label
    ax.margins(y=0.16)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))


def draw(ax, bench: str) -> None:
    draw_ours(ax, ours(bench))
    draw_tmax(ax, bench)
    draw_base(ax, bench)
    format_axes(ax, bench)
    ax.set_xlabel("Unique training tasks seen")
    ax.set_ylabel(BENCHES[bench])


def legend_handles():
    return [
        plt.Line2D(
            [],
            [],
            color=OURS,
            marker="o",
            mec="white",
            lw=1.2,
            label=f"Ours: Qwen3.5-4B, {STEP} RL steps on a pool of $N$",
        ),
        plt.Line2D(
            [],
            [],
            color=TMAX,
            marker="D",
            mec="white",
            lw=0,
            label="TMax-4B v1.1 (tasks seen estimated from its recipe)",
        ),
    ]


def main() -> None:
    plt.rcParams.update(STYLE)
    dest = OUT / "analysis"
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.5))
    for ax, bench in zip(axes, BENCHES):
        draw(ax, bench)
    fig.legend(
        handles=legend_handles(),
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.98),
        handlelength=2.0,
    )
    fig.tight_layout(w_pad=2.0)
    fig.savefig(dest / "limo_tasks_seen.pdf")
    fig.savefig(dest / "limo_tasks_seen.png", dpi=300)
    plt.close(fig)
    for bench in BENCHES:
        fig, ax = plt.subplots(figsize=(3.25, 2.5))
        draw(ax, bench)
        ax.legend(
            handles=legend_handles(),
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            frameon=False,
            handlelength=2.0,
            fontsize=6,
        )
        fig.tight_layout()
        fig.savefig(dest / f"limo_tasks_seen_{bench}.pdf")
        plt.close(fig)
    print(dest / "limo_tasks_seen.pdf")


if __name__ == "__main__":
    main()
