"""Paper figure: does the pass-rate screen matter? N=100 screened against N=100 random, step 100.

    uv run --no-project --with matplotlib python experiments/eval_terminalbench/plot_task_selection.py

- Screened: pool_size_n100 (configs/rl-n100v11.toml), 100 TMax v1.1 tasks inside the base model's zone of proximal development.
- Random: pool_size_n100_random (configs/rl-n100v11rand.toml), 100 TMax v1.1 tasks drawn with no pass-rate screen; same recipe and host.
Both after 100 updates, evaluated with the same settings as every other point. Each
marker is the mean over complete evaluation repetitions with its s.e.; the small dots are the
repetitions. The dotted line is the untrained model. Styled like plot_limo_seen.py. Writes
task_selection.pdf/.png (6.75 in) to analysis/.

Suggested caption: "Pass@1 after 100 RL updates on 100 TMax v1.1 environments chosen by the
pass-rate screen or at random. Markers: mean +/- s.e. over evaluation repetitions (dots).
Dotted line: the untrained Qwen3.5-4B."
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from plot_limo import BENCHES, LABEL_BOX, OURS, OUT, STYLE, mean_sem, repetitions

RANDOM = "#c98a2b"
BASE = "#7a7a7a"
ARMS = (  # arm, label, colour
    ("pool_size_n100_random_step100", "Random", RANDOM),
    ("pool_size_n100_step100", "Screened", OURS),
)


def draw_arm(ax, x: int, reps: list[float], colour: str) -> None:
    m, s = mean_sem(reps)
    jitter = [x - 0.12 + 0.24 * i / max(len(reps) - 1, 1) for i in range(len(reps))]
    ax.scatter(jitter, reps, s=7, color=colour, alpha=0.45, lw=0, zorder=2)
    ax.errorbar(
        [x], [m], yerr=[s], fmt="o", ms=4.5, color=colour, mec="white", mew=0.6,
        elinewidth=0.9, capsize=2, zorder=3,
    )  # fmt: skip
    ax.annotate(
        f"{m:.1f}", (x, m), textcoords="offset points", xytext=(9, 0), ha="left", va="center",
        fontsize=6.5, color=colour, zorder=4, bbox=LABEL_BOX,
    )  # fmt: skip


def draw(ax, bench: str) -> None:
    for x, (arm, _, colour) in enumerate(ARMS):
        reps = repetitions(bench, arm)
        if reps:
            draw_arm(ax, x, reps, colour)
    base = repetitions(bench, "qwen35_4b")
    if base:
        m, _ = mean_sem(base)
        ax.axhline(m, color=BASE, lw=0.9, ls=(0, (1.2, 1.6)), zorder=1)
        ax.annotate(
            f"Qwen3.5-4B (no RL): {m:.1f}", (0.99, m), xycoords=("axes fraction", "data"),
            textcoords="offset points", xytext=(0, 1.5), ha="right", va="bottom", fontsize=6.5,
            color=BASE, zorder=4, bbox=LABEL_BOX,
        )  # fmt: skip
    ax.set_xticks(range(len(ARMS)))
    ax.set_xticklabels([label for _, label, _ in ARMS])
    ax.set_xlim(-0.6, len(ARMS) - 0.4)
    ax.margins(y=0.18)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_xlabel("100 training environments")
    ax.set_ylabel(BENCHES[bench])


def main() -> None:
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.3))
    for ax, bench in zip(axes, BENCHES):
        draw(ax, bench)
    fig.tight_layout(w_pad=3.0)
    dest = OUT / "analysis"
    fig.savefig(dest / "task_selection.pdf")
    fig.savefig(dest / "task_selection.png", dpi=300)
    plt.close(fig)
    print(dest / "task_selection.pdf")


if __name__ == "__main__":
    main()
