"""Paper figure (appendix): what selecting the pool changes in the task mix.

    uv run --no-project --with matplotlib --with pandas --with pyarrow \\
        python experiments/eval_terminalbench/plot_pool_composition.py

Three sets, by TMax v1.1's own metadata (domain, task complexity, command complexity):
- the whole TMax v1.1 corpus (13,565 tasks);
- the validated tasks Docker can load, minus disk-fillers (6,837) - what the one-pass run draws from;
- the 790-task training pool (tasks the untrained 4B solves 20-80% of the time), after the swaps in
  tmin_4b/replacements.json.
Each panel gives the total-variation distance (TVD) of the pool from the corpus.

Styled like plot_limo_seen.py. Writes pool_composition.pdf/.png (6.75 in) to
workspace/experiments/eval_terminalbench/analysis/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter
from plot_limo import OURS, OUT, STYLE, WORKSPACE

HERE = Path(__file__).resolve().parent
POOL_EXP = HERE.parent / "tmin_4b"
METADATA = WORKSPACE / "corpora/tmax-13k-v1.1/metadata/data/train-00000-of-00001.parquet"
ONEPASS = HERE.parent / "one_pass_and_pool_size/manifests/n6837v11onepass.json"
SETS = {  # name -> colour
    "TMax v1.1 corpus (13,565)": "#bdbdbd",
    "Validated, loadable (6,837)": "#8fb8de",
    "Training pool (790)": OURS,
}
PANELS = {  # column -> (title, short label for each value prefix)
    "domain": ("Domain", None),
    "task_complexity": (
        "Task complexity",
        {"short": "short", "moderate": "moderate", "complex": "complex", "intricate": "intricate"},
    ),
    "command_complexity": (
        "Command complexity",
        {
            "bash-only": "bash\nonly",
            "bash and code": "bash +\ncode",
            "bash, code, and system": "+ system\nservices",
        },
    ),
}


def pool_tasks() -> list[str]:
    tasks = (POOL_EXP / "tasks.txt").read_text().split()
    swaps = json.loads((POOL_EXP / "replacements.json").read_text())["replace"]
    return [swaps[t]["with"] if t in swaps else t for t in tasks]


def short(column: str, value: str) -> str:
    labels = PANELS[column][1]
    if labels is None:
        return value.replace("_", " ")
    return next(v for k, v in labels.items() if value.startswith(k))


def shares(meta: pd.DataFrame, column: str) -> dict[str, pd.Series]:
    sets = {
        list(SETS)[0]: meta,
        list(SETS)[1]: meta[meta.task_id.isin(json.loads(ONEPASS.read_text())["tasks"])],
        list(SETS)[2]: meta[meta.task_id.isin(pool_tasks())],
    }
    return {
        name: df[column].map(lambda v: short(column, v)).value_counts(normalize=True)
        for name, df in sets.items()
    }


def draw(ax, meta: pd.DataFrame, column: str) -> None:
    by_set = shares(meta, column)
    corpus = by_set[list(SETS)[0]]
    order = list(corpus.index) if PANELS[column][1] is None else list(PANELS[column][1].values())
    width = 0.8 / len(SETS)
    for i, (name, color) in enumerate(SETS.items()):
        values = [by_set[name].get(k, 0.0) for k in order]
        ax.bar(
            [j + (i - 1) * width for j in range(len(order))],
            values,
            width=width * 0.92,
            color=color,
            label=name,
            zorder=2,
        )
    pool = by_set[list(SETS)[2]]
    tvd = 0.5 * sum(abs(pool.get(k, 0.0) - corpus.get(k, 0.0)) for k in order)
    ax.set_title(f"{PANELS[column][0]}\npool TVD {tvd:.2f}", fontsize=7.5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(
        order,
        rotation=35 if len(order) > 4 else 0,
        ha="right" if len(order) > 4 else "center",
        fontsize=6.5,
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def main() -> None:
    plt.rcParams.update(STYLE)
    meta = pd.read_parquet(METADATA, columns=["task_id", *PANELS])
    fig, axes = plt.subplots(
        1, 3, figsize=(6.75, 2.5), gridspec_kw={"width_ratios": [9, 4, 3]}, sharey=True
    )
    for ax, column in zip(axes, PANELS):
        draw(ax, meta, column)
    axes[0].set_ylabel("Share of tasks")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.97)
    )
    fig.tight_layout(w_pad=1.0)
    dest = OUT / "analysis"
    fig.savefig(dest / "pool_composition.pdf")
    fig.savefig(dest / "pool_composition.png", dpi=300)
    plt.close(fig)
    print(dest / "pool_composition.pdf")


if __name__ == "__main__":
    main()
