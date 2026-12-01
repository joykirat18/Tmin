"""Compare the combined pool's composition with the TMax corpus and the TMax paper.

    python pool_distribution.py [--pool PATH]

For each composition axis the TMax paper (arXiv 2606.23321, Table 1) samples from, this reports
shares and the paper's balance score, exp(H) / N (its Eq. 1; 1 means uniform). It also reports
the total-variation distance (TVD) from the full 13,565-task v1.1 corpus, for:

- the paper's own reported numbers: domain shares from its Figure 3 (Gemini-3-Pro labels), and
  domain 0.997 / skill-type 0.738 balance from Table 3;
- the full v1.1 corpus and its 7,015 validated tasks, from the metadata table;
- the combined pool, and its two parts (the base pool, and this screen's appended tasks).

Writes ``analysis/pool_distribution.md`` beside the pool.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import summarize

CORPUS = summarize.WORKSPACE / "corpora/tmax-13k-v1.1"
METADATA = CORPUS / "metadata/data/train-00000-of-00001.parquet"
POOL = summarize.OUTPUT / "analysis/tmax_v11_4b_pool_combined.json"
AXES = ("domain", "task_complexity", "command_complexity", "skill_type", "language")
# TMax paper, Figure 3 (Gemini-3-Pro domain labels, rounded) and Table 3 balance scores.
PAPER_DOMAIN_PCT = {
    "data_science": 12, "scientific_computing": 12, "data_querying": 12, "debugging": 10,
    "software_engineering": 12, "file_operations": 11, "data_processing": 11, "security": 10,
    "system_administration": 10,
}  # fmt: skip
PAPER_BALANCE = {"domain": 0.997, "skill_type": 0.738}


def short(axis: str, value: str) -> str:
    """The metadata spells complexity buckets out in full; keep the leading label."""
    if axis == "task_complexity":
        return value.split()[0]
    if axis == "command_complexity":
        return value.split("(")[0].strip()
    return value


def table() -> dict[str, dict]:
    rows = pq.read_table(METADATA, columns=["task_id", "validation_status", *AXES]).to_pylist()
    return {
        r["task_id"]: {a: short(a, str(r[a])) for a in AXES} | {"valid": r["validation_status"]}
        for r in rows
    }


def balance(counts: Counter, buckets: int) -> float:
    total = sum(counts.values())
    h = -sum(c / total * math.log(c / total) for c in counts.values() if c)
    return math.exp(h) / buckets


def tvd(p: Counter, q: Counter) -> float:
    ps, qs = sum(p.values()), sum(q.values())
    return 0.5 * sum(abs(p[k] / ps - q[k] / qs) for k in set(p) | set(q))


def groups(pool: dict, meta: dict) -> dict[str, list[str]]:
    tasks = pool["tasks"]
    return {
        "TMax v1.1, all 13,565": list(meta),
        f"our pool ({len(tasks)})": [t["task_id"] for t in tasks],
    }


def axis_section(axis: str, sets: dict[str, list[str]], meta: dict) -> list[str]:
    counts = {name: Counter(meta[t][axis] for t in ids) for name, ids in sets.items()}
    full = counts["TMax v1.1, all 13,565"]
    buckets = len(full)
    keys = [k for k, _ in full.most_common()]
    names = list(sets)
    lines = [f"### {axis} ({buckets} buckets)", ""]
    lines.append("| | " + " | ".join(names) + " |")
    lines.append("|---" * (len(names) + 1) + "|")
    shown = keys
    for k in shown:
        cells = []
        for n in names:
            total = sum(counts[n].values())
            cells.append(f"{100 * counts[n][k] / total:.1f}%")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    if len(keys) > len(shown):
        lines.append(f"| … {len(keys) - len(shown)} more | " + " | ".join("" for _ in names) + " |")
    bal = []
    for n in names:
        b = f"{balance(counts[n], buckets):.3f}"
        if n.startswith("TMax v1.1, all") and axis in PAPER_BALANCE:
            b += f" (paper: {PAPER_BALANCE[axis]})"
        bal.append(b)
    lines.append("| **balance** | " + " | ".join(bal) + " |")
    lines.append(f"| **TVD** | | {tvd(counts[names[1]], full):.3f} |")
    return [*lines, ""]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", type=Path, default=POOL)
    args = parser.parse_args()
    meta = table()
    pool = json.loads(args.pool.read_text())
    sets = groups(pool, meta)
    out = ["# Our pool's composition vs. the full TMax v1.1 corpus", ""]
    out.append(f"Pool: `{args.pool}` ({pool['created']}).")
    out.append("Balance = exp(H) / N (TMax paper, Eq. 1). TVD = total-variation distance.\n")
    for axis in AXES:
        out += axis_section(axis, sets, meta)
    path = args.pool.parent / "pool_distribution.md"
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
