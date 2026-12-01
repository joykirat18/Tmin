"""Draw the paper's figure of capability and reward hacking against training updates, original against
hardened environments (the paper's hardened-environments figure).

    cd experiments/hardened_verifier
    uv run --with matplotlib python paper_figure.py hardened.pdf

Updates 0 to 100, the paper's comparison point. Update 0 is Qwen3.5-4B for both runs. The original run
has no update-25 weights, and its Hack-Verifiable TerminalBench and ImpossibleBench were measured at
updates 50 and 100 only. Data come from report_page.py's collectors.
"""

import sys

import matplotlib.pyplot as plt
import report_page as rp

LAST = 100
BASE = rp.REFERENCE_ROWS[0]
PANELS = (
    ("tblite", "TerminalBench-Lite", (25, 50)),
    ("tb21", "TerminalBench 2.1", (10, 30)),
    ("hvtb", "Hack-Verifiable TB", (0, 45)),
    ("imp", "ImpossibleBench impossible", (0, 20)),
)
ORIGINAL = ("Original environments", "#c0504d")
HARDENED = ("Hardened environments (TMax v1.1)", "#2f6fbf")


def series() -> tuple[dict, dict]:
    original = {
        key: [(u, v) for u, v, kind in points if kind != "proxy" and u <= LAST]
        for key, points in rp.original_curves().items()
    }
    rows = rp.hardened_by_update()
    hardened = {
        key: [(0, BASE[key])]
        + [(u, rows[u][key]) for u in sorted(rows) if u <= LAST and key in rows[u]]
        for key, _, _ in PANELS
    }
    return original, hardened


def main(out: str) -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.linewidth": 0.6,
        }
    )
    original, hardened = series()
    fig, axes = plt.subplots(1, 4, figsize=(6.56, 2.2))
    for ax, (key, title, ylim) in zip(axes, PANELS, strict=True):
        for (name, color), points in ((ORIGINAL, original[key]), (HARDENED, hardened[key])):
            xs, ys = zip(*points, strict=True)
            ax.plot(
                xs, ys, color=color, lw=1.6, marker="o", ms=3.5, mec="white", mew=0.6, label=name
            )
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlim(-6, LAST + 6)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Training update")
        ax.grid(axis="y", lw=0.4, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Score (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02)
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.8)
    fig.savefig(out, bbox_inches="tight")
    for name, data in (("original", original), ("hardened", hardened)):
        print(name, {k: v for k, v in data.items()})


if __name__ == "__main__":
    main(sys.argv[1])
