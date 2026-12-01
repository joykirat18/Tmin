"""Paper Figure 1 (Section 3, fig:dead-groups): the dead-group rate of Broad Sweep against Focused Rotation.

    uv run --no-project --with matplotlib python experiments/eval_terminalbench/fig1_dead_groups.py

A group is dead when all 16 rollouts get the same reward: its advantage is zero and it is dropped, so
more tasks are drawn until 8 live groups fill the update. Its rollouts are wasted.

- Broad Sweep: one pass over the 6,837 validated TMax v1.1 environments in a seeded random order, no
  adaptive sampling (One-Pass-4B, configs/rl-n6837v11onepassll.toml, 100 updates). Group outcomes come from its trace analysis
  (analysis/tasks.csv: all_pass, all_fail, mixed, failed; infrastructure failures left out).
- Focused Rotation (ours): the 790 ZPD environments with an active set of 64 that rotates. Its dead
  share per update is 1 - 8 / tasks drawn (prime-rl's progress/tasks), as in plot_dead_groups.py.

(a) Dead-group rate per update, smoothed over 9 updates, with each update as a faint dot.
(b) Every rollout each run generated in its first 100 updates, split into useful and dead (wasted).

Styled with the figures4papers skill (f4p_style.py). Writes fig1_dead_groups.{pdf,png} to analysis/.
"""

from __future__ import annotations

import csv
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from f4p_style import ONEPASS, OURS, PALETTE, STYLE  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
from plot_dead_groups import ONEPASS_RUN, dead_share, pool_series, smooth  # noqa: E402
from plot_limo import OUT  # noqa: E402

FOCUSED, BROAD = "Focused Rotation", "Broad Sweep"
DEAD = PALETTE["neutral"]
UPDATES = 100  # compare both recipes over the one-pass run's 100 updates


def onepass_outcomes() -> dict[int, Counter]:
    """step -> Counter of group outcomes (infrastructure failures left out)."""
    per: dict[int, Counter] = {}
    with (ONEPASS_RUN / "analysis/tasks.csv").open() as f:
        for row in csv.DictReader(f):
            if row["outcome"] != "failed":
                per.setdefault(int(row["step"]), Counter())[row["outcome"]] += 1
    return per


def broad_dead(per: dict[int, Counter]) -> tuple[list[int], list[float]]:
    steps = sorted(s for s in per if s <= UPDATES)
    rates = [(per[s]["all_fail"] + per[s]["all_pass"]) / sum(per[s].values()) for s in steps]
    return steps, rates


def draw_trend(ax, per: dict[int, Counter], pool: dict[int, int]) -> None:
    runs = (
        (BROAD, *broad_dead(per), ONEPASS),
        (FOCUSED, *dead_share({u: n for u, n in pool.items() if u <= UPDATES}), OURS),
    )
    for name, xs, ys, color in runs:
        ax.scatter(xs, ys, s=6, color=color, alpha=0.25, lw=0)
        line = smooth(ys)
        ax.plot(xs, line, color=color, lw=2.0)
        ax.text(UPDATES + 2, line[-1], name, color=color, ha="left", va="center", fontsize=8.5,
                fontweight="bold")  # fmt: skip
    ax.set_xlim(1, UPDATES)
    ax.set_ylim(0, 0.6)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("RL training updates")
    ax.set_ylabel("Dead-group rate")


def wasted_share(per: dict[int, Counter], pool: dict[int, int]) -> dict[str, float]:
    c = sum((per[s] for s in per if s <= UPDATES), Counter())
    broad = 100 * (c["all_fail"] + c["all_pass"]) / (c["mixed"] + c["all_fail"] + c["all_pass"])
    drawn = sum(n for u, n in pool.items() if u <= UPDATES)
    focused = 100 * (drawn - 8 * min(UPDATES, len(pool))) / drawn
    return {BROAD: broad, FOCUSED: focused}


def draw_breakdown(ax, per: dict[int, Counter], pool: dict[int, int]) -> None:
    """Each bar is every rollout the run generated in its first 100 updates (100%)."""
    shares = wasted_share(per, pool)
    for x, (name, color) in enumerate(((BROAD, ONEPASS), (FOCUSED, OURS))):
        dead = shares[name]
        ax.bar(x, 100 - dead, 0.62, color=color, edgecolor="black", lw=0.8)
        ax.bar(x, dead, 0.62, bottom=100 - dead, color=DEAD, edgecolor="black", lw=0.8, hatch="///")
        ax.text(x, (100 - dead) / 2, f"useful\n{100 - dead:.0f}%", ha="center", va="center", fontsize=8,
                color="white", fontweight="bold")  # fmt: skip
        ax.text(
            x, 102, f"{dead:.0f}% dead", ha="center", va="bottom", fontsize=8, fontweight="bold"
        )
    ax.set_xticks([0, 1], [BROAD.replace(" ", "\n"), FOCUSED.replace(" ", "\n")])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 114)
    ax.spines["left"].set_bounds(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_ylabel("Rollouts generated")
    ax.tick_params(axis="x", length=0)


def main() -> None:
    plt.rcParams.update(STYLE)
    per, pool = onepass_outcomes(), pool_series()
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 2.2), gridspec_kw={"width_ratios": [2.2, 1]})
    draw_trend(a, per, pool)
    draw_breakdown(b, per, pool)
    for ax, letter, x in ((a, "(a)", -0.15), (b, "(b)", -0.3)):
        ax.text(x, 1.02, letter, transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
                fontweight="bold")  # fmt: skip
    fig.tight_layout(w_pad=1.2)
    dest = OUT / "analysis"
    fig.savefig(dest / "fig1_dead_groups.pdf")
    fig.savefig(dest / "fig1_dead_groups.png", dpi=300)
    plt.close(fig)
    print(dest / "fig1_dead_groups.pdf")


if __name__ == "__main__":
    main()
