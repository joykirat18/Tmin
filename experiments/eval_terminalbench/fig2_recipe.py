"""Figure 2 (fig:recipe): how environments move through the small-pool recipe during training.

(a) The 6,837 TMax v1.1 environments that load (one dot per 10), with the 790 the 4B model sometimes
    solves (the ZPD pool) picked out; the pool, in a fixed order balanced across task complexity and
    domain, refills an active set of 64 around the
    model, and environments leave the set as mastered (passes > 85%) or discarded (six visits used, or
    passes < 5% after two). Recipe values: tmin_4b/rl.toml.
(b) Environments that have left the active set as mastered and as discarded, at every update.
(c) The mean estimated pass rate of the active set, which rotation keeps inside the 5-85% band.
Both come from the sampler's own per-update pool metrics (fig2_data.pool_counts and
fig2_data.active_rate). Results are in other figures; this one is about training only.

Styled with the figures4papers skill (f4p_style.py); emoji come from Noto Color Emoji
(fig2_data.emoji_image). Writes analysis/fig2_recipe.{pdf,png}.
"""

from __future__ import annotations

import math
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from f4p_style import BASE, OURS, PALETTE, STYLE  # noqa: E402
from fig2_data import active_rate as active_pass_rate  # noqa: E402
from fig2_data import emoji_image, pool_counts  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from PIL import Image  # noqa: E402
from plot_limo import OUT  # noqa: E402

INK = "#1F1F1F"
ACTIVE = PALETTE["blue_secondary"]
MASTERED = PALETTE["green_3"]
DISCARDED = PALETTE["neutral_dark"]
RESERVE = PALETTE["neutral"]
GOLD = "#D99A00"
TINT = {
    "corpus": "#F4F4F4",
    "pool": "#FFF6DA",
    "active": "#EAF1FA",
    "mastered": "#E9F6E9",
    "discarded": "#EFEFEF",
}
RING = (66.0, 21.0, 12.5)  # centre x, centre y, radius of the active set


# ---------------------------------------------------------------- primitives


# Icons: a PNG named here in ICONS replaces the emoji (Flaticon icons, downloaded by hand: the site
# refuses automated requests, and its free licence needs an attribution line in the paper).
ICONS = OUT / "icons"
ICON_NAMES = {
    "📚": "corpus",
    "🎯": "zpd",
    "🗂️": "pool",
    "🔁": "active",
    "🤖": "model",
    "🐳": "sandbox",
    "✅": "verifier",
    "🎓": "mastered",
    "🗑️": "discarded",
}


def emoji(ax, char, x, y, size=0.09):
    """Place the Flaticon icon for *char* if one was downloaded, else the Noto emoji, at emoji size."""
    path = ICONS / f"{ICON_NAMES.get(char, '-')}.png"
    if path.is_file():
        image = Image.open(path).convert("RGBA")
        image = image.crop(image.getbbox())
        zoom = size * 128 / max(image.size)
    else:
        image, zoom = emoji_image(char), size
    ax.add_artist(AnnotationBbox(OffsetImage(image, zoom=zoom), (x, y), frameon=False, pad=0))


def panel(ax, x, y, w, h, key):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=TINT[key], ec="none"
        )
    )


def heading(ax, x, y, char, text, size=7.8):
    emoji(ax, char, x, y, size=0.058)
    ax.text(x + 2.4, y, text, ha="left", va="center", weight="bold", fontsize=size, color=INK)


def flow(ax, start, end, color, lw=1.5, rad=0.0, scale=9):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=scale,
            lw=lw,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
        )
    )


def note(ax, x, y, text, size=6.4, color=INK, **kw):
    ax.text(
        x,
        y,
        text,
        ha=kw.pop("ha", "center"),
        va=kw.pop("va", "center"),
        fontsize=size,
        color=color,
        **kw,
    )


# ---------------------------------------------------------------- (a) the recipe


def corpus(ax):
    panel(ax, 0, 1, 27.5, 41, "corpus")
    heading(ax, 1.6, 45.5, "📚", "TMax v1.1 corpus")
    note(ax, 13.75, 38.6, "6,837 environments")
    rng = random.Random(11)
    golds = set(rng.sample(range(684), 79))  # one dot per 10 environments: 6,837 and 790
    for i in range(684):
        x, y = rng.uniform(2.2, 25.3), rng.uniform(9.0, 35.5)
        ax.add_patch(
            Circle((x, y), 0.34, fc=GOLD if i in golds else "#C4C4C4", ec="none", zorder=2)
        )
    ax.add_patch(Circle((3.0, 5.0), 0.6, fc=GOLD, ec="none"))
    note(ax, 4.2, 5.0, "4B sometimes solves", ha="left", size=6.0)
    note(ax, 13.75, 2.6, "one dot = 10 environments", size=5.6, color=BASE)


def pool(ax):
    panel(ax, 31, 1, 14, 41, "pool")
    heading(ax, 31.4, 45.5, "🗂️", "ZPD pool")
    note(ax, 38, 38.6, "790 environments", size=5.7)
    cell = 1.6
    for i in range(79):  # one cell per 10 environments, as in the corpus
        col, row = i % 6, i // 6
        ax.add_patch(
            FancyBboxPatch(
                (33.25 + col * cell, 32.0 - row * cell),
                cell - 0.35,
                cell - 0.35,
                boxstyle="round,pad=0,rounding_size=0.2",
                fc=GOLD,
                ec="none",
            )
        )
    note(ax, 38, 7.0, "wait to enter\nthe active set", size=6.0, color=BASE)
    flow(ax, (27.8, 21.5), (30.7, 21.5), GOLD)
    emoji(ax, "🎯", 29.3, 25.3, size=0.05)


def ring_cells(ax):
    cx, cy, r = RING
    leaving = {
        6: MASTERED,
        58: DISCARDED,
    }  # a mastered one leaves up-right, a discarded one down-right
    for i in range(64):
        a = 2 * math.pi * i / 64
        color = leaving.get(i, GOLD if i == 32 else ACTIVE)
        ax.add_patch(
            FancyBboxPatch(
                (cx + r * math.cos(a) - 0.6, cy + r * math.sin(a) - 0.6),
                1.2,
                1.2,
                boxstyle="round,pad=0,rounding_size=0.25",
                fc=color,
                ec="none",
                zorder=3,
            )
        )


def ring_centre(ax):
    cx, cy, r = RING
    emoji(ax, "🤖", cx, cy + 4.6, size=0.075)
    note(ax, cx, cy + 0.4, "Qwen3.5-4B", size=6.6, weight="bold")
    emoji(ax, "🐳", cx - 5.6, cy - 3.6, size=0.042)
    note(ax, cx - 4.0, cy - 3.6, "16 rollouts", size=5.8, ha="left")
    emoji(ax, "✅", cx - 5.6, cy - 6.6, size=0.042)
    note(ax, cx - 4.0, cy - 6.6, "verifier", size=5.8, ha="left")
    for centre in (0, 120, 240):  # three identical arcs, 120 degrees apart, counterclockwise
        rotation_arc(ax, cx, cy, r + 2.6, centre - 22, centre + 22)


def rotation_arc(ax, cx, cy, radius, a0, a1, n=24):
    angles = [math.radians(a0 + (a1 - a0) * i / n) for i in range(n + 1)]
    points = [(cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in angles]
    ax.add_patch(
        FancyArrowPatch(
            path=Path(points),
            arrowstyle="-|>",
            mutation_scale=7,
            lw=1.1,
            color=OURS,
            shrinkA=0,
            shrinkB=0,
        )
    )


def active(ax):
    panel(ax, 49, 1, 34, 41, "active")
    heading(ax, 50.4, 45.5, "🔁", "Active set: 64 environments")
    ring_cells(ax)
    ring_centre(ax)
    flow(ax, (45.4, 21.0), (RING[0] - RING[2] - 1.2, RING[1]), GOLD)
    note(ax, 47.6, 23.6, "refill", size=5.8, color=BASE)


def exits(ax):
    n = pool_counts()[200]
    cards = (
        ("mastered", "🎓", "Mastered", "passes > 85%", int(n["graduated"]), 22.5, MASTERED),
        (
            "discarded",
            "🗑️",
            "Discarded",
            "6 visits, or < 5%",
            int(n["capped"] + n["exhausted"]),
            1.0,
            DISCARDED,
        ),
    )
    cx, cy, r = RING
    for key, char, name, rule, count, y, color in cards:
        panel(ax, 88, y, 22, 18.5, key)
        emoji(ax, char, 92.0, y + 13.4, size=0.06)
        note(ax, 94.6, y + 13.4, name, ha="left", size=7.4, weight="bold")
        note(ax, 99, y + 8.4, rule, size=6.2)
        note(ax, 99, y + 3.6, f"{count} by update 200", size=6.0, color=BASE)
        a = math.radians(33.75 if key == "mastered" else -33.75)
        start = (cx + (r + 1.2) * math.cos(a), cy + (r + 1.2) * math.sin(a))
        flow(ax, start, (87.6, y + 9.25), color, lw=1.6, rad=-0.12 if key == "mastered" else 0.12)


def recipe(ax):
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 48)
    ax.set_aspect("equal")
    ax.axis("off")
    corpus(ax)
    pool(ax)
    active(ax)
    exits(ax)


# ---------------------------------------------------------------- (b) pool flow and (c) results


def small_axes(ax, ylabel):
    ax.set_xlim(0, 200)
    ax.set_xticks([0, 100, 200])
    ax.set_xlabel("Training updates", fontsize=7, labelpad=1)
    ax.set_ylabel(ylabel, fontsize=7, labelpad=1)
    ax.tick_params(labelsize=6.5, length=3)


def exits_over_training(ax):
    data = pool_counts()
    steps = list(data)
    lines = (
        ("mastered", [data[s]["graduated"] for s in steps], MASTERED),
        ("discarded", [data[s]["capped"] + data[s]["exhausted"] for s in steps], DISCARDED),
    )
    for name, values, color in lines:
        ax.plot(steps, values, color=color, lw=1.8)
        ax.text(
            steps[-1] + 5,
            values[-1],
            f"{name}\n{values[-1]:.0f}",
            ha="left",
            va="center",
            fontsize=6.0,
            color=INK,
            linespacing=0.95,
        )
    ax.set_ylim(0, 250)
    ax.set_yticks([0, 100, 200])
    small_axes(ax, "Environments left")


def active_rate(ax):
    rate = active_pass_rate()
    ax.axhspan(0.05, 0.85, color=OURS, alpha=0.08, lw=0)
    ax.plot(list(rate), list(rate.values()), color=OURS, lw=1.6)
    ax.text(196, 0.8, "5-85% band", ha="right", va="top", fontsize=5.8, color=BASE)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    small_axes(ax, "Active pass rate")


def main():
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(6.75, 2.3))
    recipe(fig.add_axes((0.0, 0.02, 0.645, 0.96)))
    exits_over_training(fig.add_axes((0.715, 0.64, 0.17, 0.31)))
    active_rate(fig.add_axes((0.715, 0.13, 0.17, 0.3)))
    fig.text(0.0, 0.965, "(a)", weight="bold", fontsize=9)
    fig.text(0.638, 0.965, "(b)", weight="bold", fontsize=9)
    fig.text(0.638, 0.46, "(c)", weight="bold", fontsize=9)
    dest = OUT / "analysis"
    fig.savefig(dest / "fig2_recipe.pdf")
    fig.savefig(dest / "fig2_recipe.png", dpi=300)
    print(f"wrote {dest / 'fig2_recipe.pdf'}")


if __name__ == "__main__":
    main()
