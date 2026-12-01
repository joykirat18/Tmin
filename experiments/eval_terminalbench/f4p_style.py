"""House style for the paper's figures, from the figures4papers scientific-figure-making skill.

Its design theory is a minimalist,
high-contrast look: a Helvetica-like sans font, thick axes with the top and right spines off,
frameless legends, no grid, and a semantic palette (blue for the proposed method, red for
baselines and contrasts, green for positive variants, grey for references).

The skill's own presets are for large canvases (font 16-24, axes 2.5-3 pt). Our figures are drawn
at TMLR text width (6.75 in) and included at 100%, so every size here is the skill's compact
preset (font 16, axes 2.5) scaled by about one half: the printed figure looks the same.
"""

from __future__ import annotations

# Figure color palette.
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "neutral_dark": "#767676",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}

# Roles, so every figure colours the same thing the same way.
OURS = PALETTE["blue_main"]  # our 790-environment pool run (the proposed recipe)
TMAX = PALETTE["red_strong"]  # TMax-4B v1.1, the external comparator
ONEPASS = PALETTE["teal"]  # our one-pass baseline (no adaptive sampling)
RANDOM = "#D88F8A"  # N=100 on random tasks; the skill's lighter red, dark enough for text
BASE = PALETTE["neutral_dark"]  # untrained Qwen3.5-4B (dashed reference line)

# Line and marker sizes: the skill uses 2.5-3 pt lines and 8-10 pt markers at font 16-24.
LINE = 1.6
MARKER = 5.0
ERRORBAR = {"elinewidth": 1.0, "capsize": 2.0, "capthick": 1.0}

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"],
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
    "lines.linewidth": LINE,
    "lines.markersize": MARKER,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
}
