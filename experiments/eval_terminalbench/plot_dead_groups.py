"""Paper figure (Section 3): the share of drawn tasks whose rollout group is dead, over training.

    uv run --no-project --with matplotlib python experiments/eval_terminalbench/plot_dead_groups.py

A group is dead when all 16 rollouts get the same reward: its advantage is zero and it is dropped
(constant_trainer_batch_size, as in TMax's active sampling), so the orchestrator keeps drawing tasks
until 8 live groups fill the update. prime-rl's file monitor logs `progress/tasks`, the tasks drawn for
each update, so the dead share of an update is 1 - 8 / tasks drawn.

- One pass over the 6,837 validated v1.1 environments, no adaptive sampling (One-Pass-4B,
  configs/rl-n6837v11onepassll.toml) - the large-corpus baseline.
- The 790-environment pool with adaptive rotation (TMin-4B; updates 1-20, 21-100, 101-110,
  111-140, 141-160 and 161-200 come from six run directories, each resuming the previous one).

Styled like plot_limo_seen.py. Writes dead_groups.pdf/.png (6.75 in) and
dead_groups_single.pdf (3.25 in) to workspace/experiments/eval_terminalbench/analysis/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
from plot_limo import LABEL_BOX, OURS, OUT, STYLE, WORKSPACE

ONEPASS = "#8fb8de"
LIVE_PER_UPDATE = 8
POOL = WORKSPACE / "experiments/tmin_4b/runs"
SCALING = WORKSPACE / "experiments/one_pass_and_pool_size"
# run directory -> the updates it contributes (later resumes overwrite earlier ones). These are
# the paper runs' directory names; substitute your own runs' ids to reproduce.
POOL_RUNS = {
    "r0001_20261105T030743Z_fc3b1d8": range(1, 21),
    "r0001_20261105T151508Z_fc3b1d8": range(21, 101),
    "r0001_20261109T075708Z_fc3b1d8": range(101, 111),
    "r0001_20261110T024936Z_fc3b1d8": range(111, 141),
    "r0001_20261111T180859Z_fc3b1d8": range(141, 161),
    "r0001_20261113T082950Z_fc3b1d8": range(161, 201),
}
ONEPASS_RUN = SCALING / "n6837v11onepassll/runs/r0001_20261111T070759Z_17da0cb"
SMOOTH = 9  # updates in the centred moving average drawn over the per-update points


def tasks_per_update(run: Path) -> dict[int, int]:
    metrics = next(run.glob("output/*/monitors/file/metrics.jsonl"))
    out = {}
    for line in metrics.read_text().splitlines():
        row = json.loads(line)
        if row.get("step") is not None and "progress/tasks" in row:
            out[int(row["step"])] = int(row["progress/tasks"])
    return out


def pool_series() -> dict[int, int]:
    merged: dict[int, int] = {}
    for name, updates in POOL_RUNS.items():
        per = tasks_per_update(POOL / name)
        merged.update({u: per[u] for u in updates if u in per})
    return merged


def dead_share(tasks: dict[int, int]) -> tuple[list[int], list[float]]:
    xs = sorted(tasks)
    return xs, [max(0.0, 1 - LIVE_PER_UPDATE / tasks[x]) for x in xs]


def smooth(ys: list[float], k: int = SMOOTH) -> list[float]:
    half = k // 2
    return [
        sum(ys[max(0, i - half) : i + half + 1]) / len(ys[max(0, i - half) : i + half + 1])
        for i in range(len(ys))
    ]


def draw_series(ax, tasks: dict[int, int], color: str, label: str) -> None:
    xs, ys = dead_share(tasks)
    if not xs:
        return
    ax.scatter(xs, ys, s=5, color=color, alpha=0.35, lw=0, zorder=2)
    sm = smooth(ys)
    ax.plot(xs, sm, color=color, lw=1.6, zorder=3, label=label)
    mean = sum(ys) / len(ys)
    ax.annotate(
        f"mean {mean:.0%}",
        (xs[-1], sm[-1]),
        textcoords="offset points",
        xytext=(4, 0),
        ha="left",
        va="center",
        fontsize=6.5,
        color=color,
        zorder=4,
        bbox=LABEL_BOX,
    )


def draw(ax) -> None:
    onepass = tasks_per_update(ONEPASS_RUN)
    draw_series(
        ax,
        onepass,
        ONEPASS,
        "One pass over 6,837 environments"
        if len(onepass) >= 100
        else f"One pass over 6,837 environments ({len(onepass)} updates so far)",
    )
    draw_series(ax, pool_series(), OURS, "790-environment pool, adaptive rotation")
    ax.set_xlim(0, 215)
    ax.set_ylim(0, 0.6)
    ax.xaxis.set_major_locator(MultipleLocator(50))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("RL training updates")
    ax.set_ylabel("Drawn tasks with a dead group")


def main() -> None:
    plt.rcParams.update(STYLE)
    dest = OUT / "analysis"
    fig, ax = plt.subplots(figsize=(6.75, 2.3))
    draw(ax)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=2.0
    )
    fig.tight_layout()
    fig.savefig(dest / "dead_groups.pdf")
    fig.savefig(dest / "dead_groups.png", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.25, 2.4))
    draw(ax)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=2.0, fontsize=6
    )
    fig.tight_layout()
    fig.savefig(dest / "dead_groups_single.pdf")
    plt.close(fig)
    print(dest / "dead_groups.pdf")


if __name__ == "__main__":
    main()
