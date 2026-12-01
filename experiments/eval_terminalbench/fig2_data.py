"""Data helpers for Figure 2 (fig2_recipe.py): the TMin-4B run's per-update pool metrics.

The streaming pool sampler logs its state to prime-rl's file monitor
(`output/*/monitors/file/metrics.jsonl`) under KEY. The TMin-4B run was resumed several times, so
each update is read from the run segment that produced it (SEGMENTS: run directory, first and last
update). Replace the run ids with your own run's segments to plot a reproduction.
"""

from __future__ import annotations

import json
from functools import cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from plot_limo import WORKSPACE

RUNS = WORKSPACE / "experiments/tmin_4b/runs"
SEGMENTS = (  # run segment, first and last update taken from it
    ("r0001_20261105T030743Z_fc3b1d8", 1, 20),
    ("r0001_20261105T151508Z_fc3b1d8", 21, 100),
    ("r0001_20261109T075708Z_fc3b1d8", 101, 110),
    ("r0001_20261110T024936Z_fc3b1d8", 111, 140),
    ("r0001_20261111T180859Z_fc3b1d8", 141, 160),
    ("r0001_20261113T082950Z_fc3b1d8", 161, 200),
)
KEY = "curriculum/tmax-v11/sampler/pool/"
EMOJI_FONT = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"


def _metrics(run: str):
    path = next((RUNS / run / "output").glob("*/monitors/file/metrics.jsonl"))
    with path.open() as f:
        yield from f


def pool_counts() -> dict[int, dict[str, float]]:
    """update -> pool state (reserve, active, graduated, capped, exhausted)."""
    out = {0: {"reserve": 726, "active": 64, "graduated": 0, "capped": 0, "exhausted": 0}}
    for run, first, last in SEGMENTS:
        for line in _metrics(run):
            if KEY + "active" not in line:
                continue
            row = json.loads(line)
            if first <= row["step"] <= last:
                out[row["step"]] = {
                    k: row[KEY + k]
                    for k in ("reserve", "active", "graduated", "capped", "exhausted")
                }
    return dict(sorted(out.items()))


def active_rate() -> dict[int, float]:
    """update -> mean estimated pass rate of the active set."""
    out = {}
    for run, first, last in SEGMENTS:
        for line in _metrics(run):
            if KEY + "mean_active_rate" in line:
                row = json.loads(line)
                if first <= row["step"] <= last:
                    out[row["step"]] = row[KEY + "mean_active_rate"]
    return dict(sorted(out.items()))


@cache
def emoji_image(char: str) -> np.ndarray:
    """One Noto Color Emoji glyph as an RGBA array."""
    font = ImageFont.truetype(EMOJI_FONT, 109)  # the only size the bitmap font has
    img = Image.new("RGBA", (136, 128), (255, 255, 255, 0))
    ImageDraw.Draw(img).text((0, 0), char, font=font, embedded_color=True)
    return np.asarray(img.crop(img.getbbox()))
