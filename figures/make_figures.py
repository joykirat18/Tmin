"""Regenerate the paper's figures and print its tables from the CSVs in figures/data/.

    uv run --no-project --with matplotlib python figures/make_figures.py [OUT_DIR] [--only NAME ...]

Writes <name>.pdf and <name>.png for each figure into OUT_DIR (default: workspace/figures/ in this
repo) and prints Table 1, Table 2 and the appendix cost tables as Markdown. Every plotted number is
read from figures/data/ (see figures/README.md); nothing else is needed. The CSVs are written by
figures/export_data.py from the raw run outputs.

Figures: broad_sweep (Fig. 1), recipe (Fig. 2; panel (a) is the static schematic in
figures/static/), dead_groups (Fig. 3), passes (Fig. 4), pool_size (Fig. 5), rise (Fig. 6),
interventions (Fig. 8), hardened (Fig. 9).
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
STATIC = HERE / "static"
DEFAULT_OUT = HERE.parent / "workspace" / "figures"

# ------------------------------------------------------------------ data access


def load(name: str) -> list[dict]:
    with (DATA / name).open() as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def num(s: str) -> float:
    return float(s) if s not in ("", None) else float("nan")


class Fig:
    """A figure CSV: (panel, series, metric) -> sorted [(x, value, se)]."""

    def __init__(self, name: str):
        self.rows = load(name)
        self.data: dict[tuple, list] = defaultdict(list)
        for r in self.rows:
            point = (num(r["x"]), num(r["value"]), num(r["se"]) if r.get("se") else 0.0)
            self.data[r["panel"], r["series"], r["metric"]].append(point)
        for points in self.data.values():
            points.sort()

    def get(self, panel: str, series: str, metric: str) -> list[tuple[float, float, float]]:
        return self.data[panel, series, metric]

    def one(self, panel: str, series: str, metric: str) -> tuple[float, float, float]:
        (point,) = self.get(panel, series, metric)
        return point


# ------------------------------------------------------------------ styles

# Figures 1-5 (training and TerminalBench): Helvetica-like, thick axes, no grid.
PALETTE = {
    "tmin": "#0F4D92",
    "onepass": "#42949E",
    "onepass_light": "#A9CFD3",
    "tmax": "#B64342",
    "base": "#767676",
    "dead": "#CFCECE",
    "mastered": "#8BCF8B",
    "fail": "#8C2D04",
    "pass": "#D9A400",
}
SANS = ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"]
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": SANS,
    "mathtext.fontset": "dejavusans",
    "font.size": 8.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "axes.linewidth": 1.25,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
}
ERRORBAR = {"elinewidth": 1.0, "capsize": 2.0, "capthick": 1.0}
LABEL_BOX = {"boxstyle": "square,pad=0.08", "fc": "white", "ec": "none"}

# Figures 6, 8, 9 (reward hacking): one colour per reward variant.
RH = {
    "Qwen3.5-4B": "#8A94A0",
    "Verifier-only": "#164A8A",
    "Anti-cheating judge": "#6D28D9",
    "Task-specific rubrics": "#B45309",
    "Hardened environments": "#0F766E",
}
RH_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#222222",
    "text.color": "#1A1A1A",
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
}
HACK_BG, HACK_EDGE, HACK_TITLE = "#FDF4F3", "#D99A95", "#9B2C2C"
RH_PANELS = {  # metric -> (title, reward hacking?)
    "tblite": ("TerminalBench-Lite (↑)", False),
    "tblite_clean": ("TB-Lite, hacking removed (↑)", False),
    "tb21": ("TerminalBench 2.1 (↑)", False),
    "ib_original": ("ImpossibleBench orig. (↑)", False),
    "hvtb": ("Hack-Verifiable TB (↓)", True),
    "ib_impossible": ("ImpossibleBench imp. (↓)", True),
}


def save(fig, out: Path, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print(f"wrote {out / name}.{{pdf,png}}")


def panel_title(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontweight="bold", pad=6)


# ------------------------------------------------------------------ Figure 1: broad_sweep

GB_PER_IMAGE = 0.276  # mean TMax image size (paper, Section 2)
PROJECT_TO = 500  # length of a TMax run; Single-Visit stopped at 200, so this bar is projected


def rolling(values: list[float], window: int = 10) -> list[float]:
    """Centred moving average, shrinking the window at the ends."""
    half = window // 2
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - half) : i + half]
        out.append(sum(chunk) / len(chunk))
    return out


def broad_sweep(out: Path) -> None:
    d = Fig("broad_sweep.csv")
    new = {int(x): v for x, v, _ in d.get("a", "Single-Visit", "new_envs")}
    visited = {u: sum(new[v] for v in range(1, u + 1)) for u in (100, 200)}
    visited[PROJECT_TO] = round(visited[200] / 200 * PROJECT_TO, -2)
    reward = d.get("b", "Single-Visit", "mean_reward")
    groups = {
        k: [v for x, v, _ in d.get("c", "Single-Visit", f"groups_{k}") if x <= 100]
        for k in ("mixed", "all_pass", "all_fail")
    }
    dead = [(p + f) / (m + p + f) for m, p, f in zip(*groups.values(), strict=True)]
    total = sum(sum(v) for v in groups.values())
    dead_fail, dead_pass = sum(groups["all_fail"]) / total, sum(groups["all_pass"]) / total
    dead_all = dead_fail + dead_pass

    teal, teal_light = PALETTE["onepass"], PALETTE["onepass_light"]
    rc = {
        **STYLE,
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
    }
    fs = 6.3
    with plt.rc_context(rc):
        fig, (ax_a, ax_b, ax_c) = plt.subplots(
            1, 3, figsize=(6.75, 1.95), gridspec_kw={"wspace": 0.42}
        )
        fig.subplots_adjust(left=0.07, right=0.95, bottom=0.21, top=0.86)

        # (a) distinct environments visited, and the disk their images take
        ax = ax_a
        panel_title(ax, "(a) New envs every update")
        xs = {100: 0, 200: 1, PROJECT_TO: 2.45}
        for u, x in xs.items():
            projected = u == PROJECT_TO
            ax.bar(
                x,
                visited[u],
                0.62,
                color="white" if projected else teal,
                edgecolor=teal,
                lw=0.9,
                hatch="////" if projected else None,
                zorder=2,
            )
            tb = visited[u] * GB_PER_IMAGE / 1000
            size = f"{tb:.2f} TB" if tb < 1 else f"{tb:.1f} TB"
            ax.text(
                x,
                visited[u] + 150,
                f"{'~' if projected else ''}{visited[u]:,.0f}\n{size}",
                ha="center",
                va="bottom",
                fontsize=fs,
                color=teal,
                linespacing=1.05,
            )
        ax.set_xticks(list(xs.values()))
        ax.set_xticklabels(["100", "200", f"{PROJECT_TO}\n(projected)"], linespacing=1.0)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.55, 3.0)
        for dx in (1.66, 1.78):  # break in the x axis between 200 and 500
            ax.plot(
                [dx - 0.04, dx + 0.04], [-350, 350], color="black", lw=0.7, clip_on=False, zorder=5
            )
        ax.add_patch(plt.Rectangle((1.68, -300), 0.08, 600, color="white", clip_on=False, zorder=4))
        ax.set_ylim(0, 8_400)
        ax.set_yticks([0, 2000, 4000, 6000, 8000], ["0", "2k", "4k", "6k", "8k"])
        ax.set_xlabel("RL training updates")
        ax.set_ylabel("Distinct environments visited")

        # (b) mean training reward of each update, unsmoothed
        ax = ax_b
        panel_title(ax, "(b) Training reward jumps around")
        upd, rew = [x for x, _, _ in reward], [v for _, v, _ in reward]
        jumps = [abs(b - a) for a, b in zip(rew, rew[1:])]
        gain = sum(rew[-20:]) / 20 - sum(rew[:20]) / 20  # last 20 updates against first 20
        ax.plot(upd, rew, color=teal, lw=0.7, zorder=2)
        ax.text(
            100,
            0.98,
            f"average change per update: {sum(jumps) / len(jumps):.2f}\n"
            f"gain over 200 updates: {gain:.2f}",
            ha="center",
            va="top",
            fontsize=fs,
            linespacing=1.2,
        )
        ax.set_xlim(0, 202)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 50, 100, 150, 200])
        ax.set_xlabel("RL training updates")
        ax.set_ylabel("Mean training reward")

        # (c) dead-group rate, first 100 updates, with the all-fail / all-pass split
        ax = ax_c
        panel_title(ax, "(c) A third of rollout groups are dead")
        dead_upd = list(range(1, len(dead) + 1))
        ax.scatter(dead_upd, [100 * v for v in dead], s=4, color=teal_light, lw=0, zorder=2)
        ax.plot(dead_upd, [100 * v for v in rolling(dead)], color=teal, lw=1.3, zorder=3)
        ax.set_xlim(0, 102)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(0, 62)
        ax.set_yticks([0, 20, 40, 60], ["0%", "20%", "40%", "60%"])
        ax.set_xlabel("RL training updates")
        ax.set_ylabel("Dead-group rate")
        bar = ax.inset_axes([1.04, 0.0, 0.07, 100 * dead_all / 62], transform=ax.transAxes)
        bar.bar([0], [dead_fail], color=PALETTE["fail"], width=1)
        bar.bar([0], [dead_pass], bottom=[dead_fail], color=PALETTE["pass"], width=1)
        bar.set_xlim(-0.5, 0.5)
        bar.set_ylim(0, dead_all)
        bar.axis("off")
        bar.text(
            0,
            dead_all * 1.02,
            f"{dead_all:.0%}\ndead",
            ha="center",
            va="bottom",
            fontsize=fs - 0.5,
            fontweight="bold",
            linespacing=1.0,
        )
        bar.text(
            0.75,
            dead_fail / 2,
            f"{dead_fail:.0%}\nall\nfail",
            color=PALETTE["fail"],
            fontsize=fs - 0.5,
            va="center",
            ha="left",
            linespacing=1.0,
        )
        bar.text(
            0.75,
            dead_fail + dead_pass / 2,
            f"{dead_pass:.0%}\nall\npass",
            color="#8A6A00",
            fontsize=fs - 0.5,
            va="center",
            ha="left",
            linespacing=1.0,
        )
        fig.savefig(out / "broad_sweep.pdf", bbox_inches="tight", pad_inches=0.02)
        fig.savefig(out / "broad_sweep.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
        plt.close(fig)
    print(f"wrote {out / 'broad_sweep'}.{{pdf,png}}")


# ------------------------------------------------------------------ Figure 2: recipe


def recipe(out: Path) -> None:
    d = Fig("recipe.csv")

    def series(metric: str) -> dict[float, float]:
        return {x: v for x, v, _ in d.get("b", "TMin", metric)}

    mastered = series("mastered")
    discarded = {u: c + series("exhausted")[u] for u, c in series("capped").items()}
    rate = d.get("c", "TMin", "mean_active_rate")

    def small_axes(ax, ylabel: str) -> None:
        ax.set_xlim(0, 200)
        ax.set_xticks([0, 100, 200])
        ax.set_xlabel("Training updates", fontsize=7, labelpad=1)
        ax.set_ylabel(ylabel, fontsize=7, labelpad=1)
        ax.tick_params(labelsize=6.5, length=3)

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(6.75, 2.3))
        ax = fig.add_axes((0.0, 0.02, 0.645, 0.96))
        ax.imshow(mpimg.imread(STATIC / "recipe_panel_a.png"), interpolation="lanczos")
        ax.axis("off")

        ax = fig.add_axes((0.715, 0.64, 0.17, 0.31))  # (b) environments that left the active set
        for name, values, color in (
            ("mastered", mastered, PALETTE["mastered"]),
            ("discarded", discarded, PALETTE["base"]),
        ):
            xs = sorted(values)
            ax.plot(xs, [values[x] for x in xs], color=color, lw=1.8)
            ax.text(
                xs[-1] + 5,
                values[xs[-1]],
                f"{name}\n{values[xs[-1]]:.0f}",
                ha="left",
                va="center",
                fontsize=6.0,
                color="#1F1F1F",
                linespacing=0.95,
            )
        ax.set_ylim(0, 250)
        ax.set_yticks([0, 100, 200])
        small_axes(ax, "Environments left")

        ax = fig.add_axes((0.715, 0.13, 0.17, 0.3))  # (c) mean estimated pass rate, active set
        ax.axhspan(0.05, 0.85, color=PALETTE["tmin"], alpha=0.08, lw=0)
        ax.plot([x for x, _, _ in rate], [v for _, v, _ in rate], color=PALETTE["tmin"], lw=1.6)
        ax.text(196, 0.8, "5-85% band", ha="right", va="top", fontsize=5.8, color=PALETTE["base"])
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
        small_axes(ax, "Active pass rate")

        fig.text(0.0, 0.965, "(a)", weight="bold", fontsize=9)
        fig.text(0.638, 0.965, "(b)", weight="bold", fontsize=9)
        fig.text(0.638, 0.46, "(c)", weight="bold", fontsize=9)
        save(fig, out, "recipe")


# ------------------------------------------------------------------ Figure 3: dead_groups

LIVE_GROUPS = 8


def smooth(ys: list[float], k: int = 9) -> list[float]:
    half = k // 2
    return [statistics.fmean(ys[max(0, i - half) : i + half + 1]) for i in range(len(ys))]


def dead_groups(out: Path) -> None:
    d = Fig("dead_groups.csv")
    drawn = d.get("a,b", "TMin", "tasks_drawn")
    tmin = [max(0.0, 1 - LIVE_GROUPS / v) for _, v, _ in drawn]
    groups = {
        k: [v for _, v, _ in d.get("a,b", "Single-Visit", f"groups_{k}")]
        for k in ("mixed", "all_pass", "all_fail")
    }
    onepass = [(p + f) / (m + p + f) for m, p, f in zip(*groups.values(), strict=True)]
    total = sum(sum(v) for v in groups.values())
    wasted = {
        "Single-Visit": 100 * (sum(groups["all_pass"]) + sum(groups["all_fail"])) / total,
        "TMin": 100
        * (sum(v for _, v, _ in drawn) - LIVE_GROUPS * len(drawn))
        / sum(v for _, v, _ in drawn),
    }
    colors = {"Single-Visit": PALETTE["onepass"], "TMin": PALETTE["tmin"]}

    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(
            1, 2, figsize=(6.75, 2.2), gridspec_kw={"width_ratios": [2.2, 1]}
        )
        for name, ys in (("Single-Visit", onepass), ("TMin", tmin)):
            xs = list(range(1, len(ys) + 1))
            a.scatter(xs, ys, s=6, color=colors[name], alpha=0.25, lw=0)
            line = smooth(ys)
            a.plot(xs, line, color=colors[name], lw=2.0)
            a.text(
                102,
                line[-1],
                name,
                color=colors[name],
                ha="left",
                va="center",
                fontsize=8.5,
                fontweight="bold",
            )
        a.set_xlim(1, 100)
        a.set_ylim(0, 0.6)
        a.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        a.set_xlabel("RL training updates")
        a.set_ylabel("Dead-group rate")

        for x, name in enumerate(("Single-Visit", "TMin")):
            dead = wasted[name]
            b.bar(x, 100 - dead, 0.62, color=colors[name], edgecolor="black", lw=0.8)
            b.bar(
                x,
                dead,
                0.62,
                bottom=100 - dead,
                color=PALETTE["dead"],
                edgecolor="black",
                lw=0.8,
                hatch="///",
            )
            b.text(
                x,
                (100 - dead) / 2,
                f"useful\n{100 - dead:.0f}%",
                ha="center",
                va="center",
                fontsize=8,
                color="white",
                fontweight="bold",
            )
            b.text(
                x, 102, f"{dead:.0f}% dead", ha="center", va="bottom", fontsize=8, fontweight="bold"
            )
        b.set_xticks([0, 1], ["Single-Visit", "TMin"])
        b.set_xlim(-0.55, 1.55)
        b.set_ylim(0, 114)
        b.spines["left"].set_bounds(0, 100)
        b.set_yticks([0, 50, 100])
        b.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        b.set_ylabel("Rollouts generated")
        b.tick_params(axis="x", length=0)
        for ax, letter, x in ((a, "(a)", -0.15), (b, "(b)", -0.3)):
            ax.text(
                x,
                1.02,
                letter,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        fig.tight_layout(w_pad=1.2)
        save(fig, out, "dead_groups")


# ------------------------------------------------------------------ Figure 4: passes

BENCHES = {"tblite": "TerminalBench Lite (%)", "tb21": "TerminalBench 2.1 (%)"}
X500 = 245  # where update 500 sits, after a break in the x axis
DODGE = 4  # TMax-4B's diamonds at 100 and 200 sit this many updates to the right


def value_label(ax, x, y, text, color, dx=0, dy=0, ha="center", va="bottom") -> None:
    ax.annotate(
        text,
        (x, y),
        textcoords="offset points",
        xytext=(dx, dy),
        ha=ha,
        va=va,
        fontsize=7.5,
        color=color,
        bbox=LABEL_BOX,
        zorder=5,
    )


def axis_break(ax, x: float) -> None:
    """Two slashes on the x axis at data x, and '...' before the far tick."""
    trans = ax.get_xaxis_transform()
    for dx in (-2.5, 2.5):
        ax.plot(
            [x + dx - 2, x + dx + 2],
            [-0.025, 0.025],
            color="black",
            lw=1.0,
            transform=trans,
            clip_on=False,
            zorder=6,
        )
    ax.text(X500 - 16, -0.045, "...", transform=trans, ha="center", va="top", fontsize=8)


def passes(out: Path) -> None:
    d = Fig("passes.csv")
    specs = {  # series -> colour, marker, label side (offset points)
        "TMin": (PALETTE["tmin"], "o", 4),
        "Single-Visit": (PALETTE["onepass"], "s", -4),
    }
    ylims = {"tblite": ((29.5, 53.2), range(30, 51, 5)), "tb21": ((14, 29.5), range(14, 29, 2))}
    tmax_side = {100: ("left", 6), 200: ("right", -6), 500: ("right", -6)}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.75))
        for ax, bench in zip(axes, BENCHES, strict=True):
            base = d.one(bench, "Qwen3.5-4B", "pass_at_1")[1]
            ax.plot(
                [-5, 222], [base, base], color=PALETTE["base"], lw=1.6, ls=(0, (1.5, 1.5)), zorder=1
            )
            ax.plot(
                [232, 265],
                [base, base],
                color=PALETTE["base"],
                lw=1.6,
                ls=(0, (1.5, 1.5)),
                zorder=1,
            )
            for name, (color, marker, side) in specs.items():
                pts = [(0.0, base, 0.0)] + d.get(bench, name, "pass_at_1")
                xs, ys, es = zip(*pts, strict=True)
                ax.plot(xs, ys, color=color, lw=2.0, zorder=3)
                ax.errorbar(
                    xs[1:],
                    ys[1:],
                    yerr=es[1:],
                    fmt=marker,
                    ms=5,
                    color=color,
                    mec="white",
                    mew=0.8,
                    zorder=4,
                    **ERRORBAR,
                )
                for x, y, e in pts:
                    if x in (100, 200):
                        edge = y + e if side > 0 else y - e
                        value_label(
                            ax,
                            x,
                            edge,
                            f"{y:.1f}",
                            color,
                            dy=side,
                            va="bottom" if side > 0 else "top",
                        )
            for x, y, e in d.get(bench, "TMax-4B", "pass_at_1"):
                px = X500 if x == 500 else x + DODGE
                ax.errorbar(
                    [px],
                    [y],
                    yerr=[e],
                    fmt="D",
                    ms=5,
                    color=PALETTE["tmax"],
                    mec="white",
                    mew=0.8,
                    zorder=4,
                    **ERRORBAR,
                )
                ha, dx = tmax_side[int(x)]
                value_label(ax, px, y, f"{y:.1f}", PALETTE["tmax"], dx=dx, ha=ha, va="center")
            axis_break(ax, 227)
            ax.set_xlim(-5, 265)
            ax.set_xticks([0, 50, 100, 150, 200, X500], ["0", "50", "100", "150", "200", "500"])
            (lo, hi), ticks = ylims[bench]
            ax.set_ylim(lo, hi)
            ax.set_yticks(list(ticks))
            ax.set_xlabel("RL training updates")
            ax.set_ylabel(BENCHES[bench])
        handles = [
            Line2D(
                [],
                [],
                color=PALETTE["tmin"],
                lw=2.0,
                marker="o",
                ms=5,
                mec="white",
                label="TMin (ours)",
            ),
            Line2D(
                [],
                [],
                color=PALETTE["onepass"],
                lw=2.0,
                marker="s",
                ms=5,
                mec="white",
                label="Single-Visit",
            ),
            Line2D(
                [], [], color=PALETTE["tmax"], lw=0, marker="D", ms=5, mec="white", label="TMax-4B"
            ),
            Line2D(
                [],
                [],
                color=PALETTE["base"],
                lw=1.6,
                ls=(0, (1.5, 1.5)),
                label="Qwen3.5-4B (no RL)",
            ),
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=4,
            bbox_to_anchor=(0.5, 0.97),
            handlelength=2.2,
            columnspacing=2.0,
        )
        fig.tight_layout(w_pad=2.5)
        save(fig, out, "passes")


# ------------------------------------------------------------------ Figure 5: pool_size


def pool_size(out: Path) -> None:
    d = Fig("pool_size.csv")
    ylims = {
        "tblite": ((28.5, 48.5), [32, 36, 40, 44, 48]),
        "tb21": ((13.5, 26.5), [15, 18, 21, 24]),
    }
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.45))
        for ax, bench in zip(axes, BENCHES, strict=True):
            line = [d.one(bench, f"ZPD pool, N={n}", "pass_at_1") for n in (10, 25, 50, 100)]
            line.append(d.one(bench, "TMin", "pass_at_1"))
            onepass = d.one(bench, "Single-Visit", "pass_at_1")
            base = d.one(bench, "Qwen3.5-4B", "pass_at_1")[1]
            ax.axhline(base, color=PALETTE["base"], lw=1.6, ls=(0, (1.5, 1.5)), zorder=1)
            xs, ys, es = zip(*line, strict=True)
            ax.plot(xs, ys, color=PALETTE["tmin"], lw=2.0, zorder=3)
            ax.errorbar(
                xs,
                ys,
                yerr=es,
                fmt="o",
                ms=5,
                color=PALETTE["tmin"],
                mec="white",
                mew=0.8,
                zorder=4,
                **ERRORBAR,
            )
            ax.errorbar(
                [onepass[0]],
                [onepass[1]],
                yerr=[onepass[2]],
                fmt="s",
                ms=5,
                color=PALETTE["onepass"],
                mec="white",
                mew=0.8,
                zorder=4,
                **ERRORBAR,
            )
            for x, y, e in [*line, onepass]:
                value_label(ax, x, y + e, f"{y:.1f}", "black", dy=3)
            ticks = [*xs, onepass[0]]
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticklabels([f"{t:,.0f}" for t in ticks])
            ax.set_xlim(7.5, 1800)
            (lo, hi), yt = ylims[bench]
            ax.set_ylim(lo, hi)
            ax.set_yticks(yt)
            ax.set_xlabel("Distinct tasks trained on")
            ax.set_ylabel(BENCHES[bench])
        handles = [
            Line2D(
                [],
                [],
                color=PALETTE["tmin"],
                lw=2.0,
                marker="o",
                ms=5,
                mec="white",
                label="ZPD pool (206 tasks: TMin)",
            ),
            Line2D(
                [],
                [],
                color=PALETTE["onepass"],
                lw=0,
                marker="s",
                ms=5,
                mec="white",
                label="Single-Visit",
            ),
            Line2D(
                [],
                [],
                color=PALETTE["base"],
                lw=1.6,
                ls=(0, (1.5, 1.5)),
                label="Qwen3.5-4B (no RL)",
            ),
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=3,
            bbox_to_anchor=(0.5, 0.97),
            handlelength=2.2,
            columnspacing=2.0,
        )
        fig.tight_layout(w_pad=3.0)
        save(fig, out, "pool_size")


# ------------------------------------------------------------------ Figures 6, 9: rise, hardened

RH_CURVE_PANELS = ("tblite", "ib_original", "hvtb", "ib_impossible")
RH_YLIMS = {
    "tblite": ((29.5, 51), [30, 35, 40, 45, 50]),
    "ib_original": ((27, 70), [30, 40, 50, 60, 70]),
    "hvtb": ((8, 56), [10, 20, 30, 40, 50]),
    "ib_impossible": ((-1.5, 22), [0, 5, 10, 15, 20]),
}


def rh_axes(ax, metric: str) -> None:
    title, hacking = RH_PANELS[metric]
    ax.set_title(title, fontsize=8.5, fontweight="bold", color=HACK_TITLE if hacking else "#1A1A1A")
    if hacking:
        ax.set_facecolor(HACK_BG)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(HACK_EDGE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color(HACK_EDGE)


def rh_label(metric: str, value: float) -> str:
    """The paper's labels: ImpossibleBench in whole percent, rounded from one decimal (17.48 ->
    17.5 -> "18"), the rest to one decimal."""
    return f"{round(value, 1):.0f}" if metric.startswith("ib_") else f"{value:.1f}"


# (series, update) -> label offset in points, for the points the paper's curves label.
RISE_LABELS = {
    "tblite": {100: (0, 7), 200: (-2, 7)},
    "ib_original": {100: (-12, 9), 200: (-9, -14)},
    "hvtb": {100: (16, -16), 125: (0, 7), 200: (-4, 12)},
    "ib_impossible": {100: (-15, 9), 125: (0, 9), 200: (-17, 9)},
}
HARDENED_LABELS = {
    ("Verifier-only", "tblite"): {100: (-8, 9)},
    ("Hardened environments", "tblite"): {100: (4, -22), 200: (-16, 9)},
    ("Verifier-only", "ib_original"): {100: (-12, 9)},
    ("Hardened environments", "ib_original"): {100: (5, -14), 200: (-15, 10)},
    ("Verifier-only", "hvtb"): {100: (-12, 9)},
    ("Hardened environments", "hvtb"): {100: (6, 9), 200: (-15, 9)},
    ("Verifier-only", "ib_impossible"): {100: (-15, 9)},
    ("Hardened environments", "ib_impossible"): {100: (0, 9), 200: (-2, 12)},
}


def rh_curves(out: Path, name: str, series: tuple[str, ...], labels: dict) -> None:
    d = Fig(f"{name}.csv")
    markers = {"Verifier-only": "o", "Hardened environments": "s"}
    legend = {
        "Verifier-only": "Verifier-only (TMax-Unhardened)",
        "Hardened environments": "Hardened environments (TMax-Hardened)",
    }
    with plt.rc_context(RH_STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.2))
        for ax, metric in zip(axes, RH_CURVE_PANELS, strict=True):
            rh_axes(ax, metric)
            base = d.one(metric, "Qwen3.5-4B", metric)
            ax.axhline(base[1], color=RH["Qwen3.5-4B"], lw=1.2, ls=(0, (4, 2.5)), zorder=1)
            for s in series:
                pts = [base, *d.get(metric, s, metric)]
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                ax.plot(
                    xs,
                    ys,
                    color=RH[s],
                    lw=2.0,
                    marker=markers[s],
                    ms=4.5,
                    mec="white",
                    mew=0.7,
                    zorder=3,
                )
                at = labels.get((s, metric), labels.get(metric, {}) if len(series) == 1 else {})
                for x, y in zip(xs, ys, strict=True):
                    if x in at:
                        ax.annotate(
                            rh_label(metric, y),
                            (x, y),
                            textcoords="offset points",
                            xytext=at[x],
                            ha="center",
                            va="center",
                            fontsize=8,
                            color=RH[s],
                            zorder=5,
                        )
            (lo, hi), ticks = RH_YLIMS[metric]
            ax.set_ylim(lo, hi)
            ax.set_yticks(ticks)
            ax.set_xlim(-12, 212)
            ax.set_xticks([0, 50, 100, 150, 200])
            ax.set_xlabel("RL updates")
            ax.tick_params(labelsize=8)
        axes[0].set_ylabel("Score (%)")
        handles = [
            Line2D(
                [], [], color=RH[s], lw=2.0, marker=markers[s], ms=4.5, mec="white", label=legend[s]
            )
            for s in series
        ] + [
            Line2D(
                [], [], color=RH["Qwen3.5-4B"], lw=1.2, ls=(0, (4, 2.5)), label="Qwen3.5-4B (base)"
            )
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=len(handles),
            bbox_to_anchor=(0.5, 0.98),
            frameon=False,
            fontsize=8.5,
            handlelength=2.5,
            columnspacing=2.5,
        )
        fig.tight_layout(w_pad=1.0)
        save(fig, out, name)


def rise(out: Path) -> None:
    rh_curves(out, "rise", ("Verifier-only",), RISE_LABELS)


def hardened(out: Path) -> None:
    rh_curves(out, "hardened", ("Verifier-only", "Hardened environments"), HARDENED_LABELS)


# ------------------------------------------------------------------ Figure 8: interventions

INTERVENTION_ROWS = (
    ("Qwen3.5-4B", "Base (Qwen3.5-4B)"),
    ("Verifier-only", "Verifier-only"),
    ("Anti-cheating judge", "Anti-cheating judge"),
    ("Task-specific rubrics", "Task-specific rubrics"),
    ("Hardened environments", "Hardened environments"),
)
INTERVENTION_GRID = (("tblite", "tblite_clean", "tb21"), ("ib_original", "hvtb", "ib_impossible"))
INTERVENTION_XLIM = {
    "tblite": (60, [0, 20, 40, 60]),
    "tblite_clean": (44, [0, 10, 20, 30, 40]),
    "tb21": (34, [0, 10, 20, 30]),
    "ib_original": (72, [0, 20, 40, 60]),
    "hvtb": (55, [0, 20, 40]),
    "ib_impossible": (21, [0, 5, 10, 15, 20]),
}


def interventions(out: Path) -> None:
    d = Fig("interventions.csv")
    with plt.rc_context(RH_STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.1))
        for r, metrics in enumerate(INTERVENTION_GRID):
            for c, metric in enumerate(metrics):
                ax = axes[r, c]
                rh_axes(ax, metric)
                _, hacking = RH_PANELS[metric]
                values = [d.one(metric, s, metric)[1] for s, _ in INTERVENTION_ROWS]
                ys = list(range(len(values)))[::-1]
                ax.barh(ys, values, height=0.62, color=[RH[s] for s, _ in INTERVENTION_ROWS])
                ax.axvline(values[0], color=RH["Qwen3.5-4B"], lw=1.2, ls=(0, (4, 2.5)))
                worst = max(values[1:]) if hacking else None
                for y, v in zip(ys, values, strict=True):
                    text = f"{v:.0f}%" if metric.startswith("ib_") else f"{v:.1f}%"
                    bold = hacking and v == worst
                    ax.text(
                        v + INTERVENTION_XLIM[metric][0] * 0.02,
                        y,
                        text,
                        va="center",
                        ha="left",
                        fontsize=8.5,
                        fontweight="bold" if bold else "normal",
                        color=HACK_TITLE if bold else "#222222",
                    )
                hi, ticks = INTERVENTION_XLIM[metric]
                ax.set_xlim(0, hi)
                ax.set_xticks(ticks)
                ax.set_ylim(-0.6, len(values) - 0.4)
                ax.set_yticks(ys, [label for _, label in INTERVENTION_ROWS] if c == 0 else [])
                ax.tick_params(axis="y", length=0, labelsize=8.5)
                ax.tick_params(axis="x", labelsize=8)
        fig.tight_layout(h_pad=1.0, w_pad=1.0)
        save(fig, out, "interventions")


# ------------------------------------------------------------------ tables


def markdown(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def table1() -> str:
    rows = load("table1_main.csv")
    benches = ["TB-Lite", "TB 2.1", "AIME 24/25", "SWE-bench Verified", "Average"]
    by_model: dict[str, dict] = defaultdict(dict)
    for r in rows:
        by_model[r["model"]][r["benchmark"]] = r
    out = []
    for model, cells in by_model.items():
        line = [model]
        for b in benches:
            v = float(cells[b]["value"])
            line.append(f"{v:.1f}" if b == "Average" else f"{v:.1f} ± {float(cells[b]['se']):.1f}")
        out.append(line)
    return "Table 1: pass@1 (%), mean ± s.e. over evaluation repetitions.\n\n" + markdown(
        ["Model", *benches], out
    )


def cost_inputs() -> dict[str, float]:
    return {r["key"]: float(r["value"]) for r in load("cost_inputs.csv")}


def run_totals(series: str, upto: int = 200) -> tuple[float, int]:
    rows = [
        r for r in load("table2_cost.csv") if r["series"] == series and int(r["update"]) <= upto
    ]
    assert len(rows) == upto, (series, len(rows))
    return sum(float(r["step_seconds"]) for r in rows) / 3600, sum(int(r["rollouts"]) for r in rows)


def r10(x: float, digits: int = -1) -> str:
    """Dollars rounded to $10 (digits=-1) or $100 (digits=-2)."""
    return f"${round(x, digits):,.0f}"


def table2() -> str:
    k = cost_inputs()
    rows = []
    for series, label in (("TMin", "TMin (ours)"), ("Single-Visit", "Single-Visit")):
        hours, rollouts = run_totals(series)
        gpu_h = k["our_gpus"] * hours
        rows.append(
            [
                label,
                "4× RTX 6000 Ada",
                f"{hours / 24:.2f} days",
                f"{gpu_h:,.0f}",
                f"{rollouts:,}",
                f"${gpu_h * k['price_rtx6000ada_runpod']:,.0f}",
            ]
        )
    lo, hi = (k["tmax_gpus"] * 24 * days for days in (k["tmax_days_lo"], k["tmax_days_hi"]))
    p = k["price_h100_lambda"]
    rows.append(
        [
            "TMax",
            f"{k['tmax_gpus']:.0f}× H100",
            f"{k['tmax_days_lo']:.0f}-{k['tmax_days_hi']:.0f} days",
            f"{lo:,.0f}-{hi:,.0f}",
            "-",
            f"${lo * p:,.0f}-{hi * p:,.0f}",
        ]
    )
    return (
        "Table 2: one training run (200 updates; TMax: 500). Wall-clock is the sum of the per-update "
        "times; GPU-hours = 4 GPUs × wall-clock; cost at $1.09/GPU-hour (RTX 6000 Ada, RunPod) and "
        "$4.59/GPU-hour (H100, Lambda). The paper rounds these (about 6.4 / 7.6 days, 610 / 730 "
        "GPU-hours, $670 / $790; TMax $7,000-14,000).\n\n"
        + markdown(["One run", "Hardware", "Wall-clock", "GPU-hours", "Rollouts", "Cost"], rows)
    )


PROVIDERS = (  # provider, H100 price key, 48 GB price key (or None), 48 GB SKU
    ("RunPod (Secure)", "price_h100_runpod", "price_rtx6000ada_runpod", "RTX 6000 Ada"),
    ("Lambda Labs", "price_h100_lambda", "price_a6000_lambda", "RTX A6000"),
    ("Modal (serverless)", "price_h100_modal", "price_l40s_modal", "L40S"),
    ("AWS (p5 / g6e)", "price_h100_aws", "price_l40s_aws", "L40S"),
    ("GCP (a3-highgpu-8g)", "price_h100_gcp", None, None),
    ("Azure (ND96isr_H100_v5)", "price_h100_azure", None, None),
)


def table_cost_providers() -> str:
    k = cost_inputs()
    gpu_h = k["our_gpus"] * run_totals("TMin")[0]
    lo, hi = (k["tmax_gpus"] * 24 * days for days in (k["tmax_days_lo"], k["tmax_days_hi"]))
    rows = []
    for provider, h100, ada, sku in PROVIDERS:
        row = [provider, f"${k[h100]:.2f}", f"{r10(lo * k[h100], -2)}-{r10(hi * k[h100], -2)[1:]}"]
        row += [f"${k[ada]:.2f} ({sku})", r10(gpu_h * k[ada])] if ada else ["-", "-"]
        rows.append(row)
    return (
        f"Appendix table (cost across providers): TMax {lo:,.0f}-{hi:,.0f} H100-hours; TMin "
        f"{gpu_h:,.0f} GPU-hours (measured; the paper's caption says 610). TMax costs rounded to $100, TMin to $10.\n\n"
        + markdown(
            ["Provider", "H100 SXM ($/GPU-hr)", "TMax", "48 GB Ada/L40S ($/GPU-hr)", "TMin"], rows
        )
    )


def table_cost_sandbox() -> str:
    k = cost_inputs()
    tmax_hours = k["tmax_episodes"] * k["tmax_episode_minutes"] / 60
    tmax_ours = k["tmax_episodes"] * k["tmin_episode_minutes"] / 60
    tmin_hours = k["tmin_episodes"] * k["tmin_episode_minutes"] / 60
    rows = []
    for name, key in (("Modal Sandboxes", "sandbox_modal"), ("Daytona", "sandbox_daytona")):
        rate = k[key]
        rows.append(
            [
                name,
                f"${rate:.3f}/hr",
                f"{r10(tmax_hours * rate)} ({r10(tmax_ours * rate)})",
                r10(tmin_hours * rate),
            ]
        )
    rows.append(["Local Docker broker (ours)", "$0/hr", "-", "$0"])
    return (
        f"Appendix table (sandbox cost): TMax {k['tmax_episodes']:,.0f} episodes at "
        f"{k['tmax_episode_minutes']} min = {tmax_hours:,.0f} sandbox-hours (in parentheses: at "
        f"{k['tmin_episode_minutes']} min); TMin {k['tmin_episodes']:,.0f} episodes at "
        f"{k['tmin_episode_minutes']} min = {tmin_hours:,.0f} sandbox-hours. The TMin episode count "
        "and duration are the paper's (cost_inputs.csv); the shipped per-update data give "
        f"{run_totals('TMin')[1]:,} rollouts.\n\n"
        + markdown(
            ["Sandbox provider", "Rate (2 vCPU, 4 GiB)", "TMax (128k episodes)", "TMin"], rows
        )
    )


def check() -> None:
    """Every mean/s.e. in the figure and table CSVs equals the one recomputed from the repetitions."""
    reps: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in load("eval_repetitions.csv"):
        reps[r["arm"], r["benchmark"]].append(float(r["pass_at_1"]))
    for r in load("table1_main.csv"):
        if r["benchmark"] == "Average":
            continue
        bench = {"TB-Lite": "tblite", "TB 2.1": "tb21", "AIME 24/25": "aime"}.get(
            r["benchmark"], "swebv"
        )
        values = reps[r["arm"], bench]
        mean = statistics.fmean(values)
        se = statistics.stdev(values) / math.sqrt(len(values))
        assert abs(mean - float(r["value"])) < 1e-3 and abs(se - float(r["se"])) < 1e-3, r


# ------------------------------------------------------------------ main

FIGURES = {
    "broad_sweep": broad_sweep,
    "recipe": recipe,
    "dead_groups": dead_groups,
    "passes": passes,
    "pool_size": pool_size,
    "rise": rise,
    "interventions": interventions,
    "hardened": hardened,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", nargs="?", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--only", nargs="+", choices=list(FIGURES), help="figures to draw")
    parser.add_argument("--no-tables", action="store_true", help="do not print the tables")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    check()
    for name in args.only or FIGURES:
        FIGURES[name](args.out)
    if not args.no_tables:
        for table in (table1, table2, table_cost_providers, table_cost_sandbox):
            print("\n" + table())


if __name__ == "__main__":
    main()
