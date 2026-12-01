"""Pick the TMax v1.1 tasks to screen, the same number from every complexity × domain cell.

    uv run --with pandas --with pyarrow python \
        experiments/hardened_verifier/select_candidates.py

Candidates are v1.1 tasks with `validation_status = "validated"` (a strong model passed the
hardened verifier; 7,015 of 13,565). Each of the 36 cells of task complexity (short, moderate,
complex, intricate) × domain (9) gives PER_CELL of them. Within a cell, tasks from the 611-task
TMax v1.0 screened 4B pool (unhardened_verifier_stage1) come first, since the 4B passed them sometimes under the old verifiers, then the
other validated tasks; each group is shuffled with SEED. The list goes round-robin across cells, so
any prefix of it is balanced too. Writes candidates.json to the experiment's workspace.

A second batch, candidates_2.json, takes the next MORE_PER_CELL tasks of each cell in the same order,
for extending a pool whose reserve runs dry during training. The first batch is unchanged by it.
"""

import json
import random
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "workspace/experiments/hardened_verifier"
# The TMax v1.1 task metadata, pinned to the revision the paper's pool was chosen from.
METADATA = ("TMaxxx/tmax-13k-v1.1-metadata", "bd6aa1e576948162025249e9bcd0401a73573f98")


def metadata_path() -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        METADATA[0],
        "data/train-00000-of-00001.parquet",
        repo_type="dataset",
        revision=METADATA[1],
    )


OLD_POOL = REPO / "workspace/experiments/unhardened_verifier_stage1/selection.json"
PER_CELL = 24
MORE_PER_CELL = 10
SEED = 20261104
TIERS = ("short", "moderate", "complex", "intricate")


def cell_order(tasks: pd.DataFrame, old_pool: set[str], rng: random.Random) -> list[str]:
    ids = sorted(tasks.task_id)
    first = [t for t in ids if t in old_pool]
    rest = [t for t in ids if t not in old_pool]
    rng.shuffle(first)
    rng.shuffle(rest)
    return first + rest


def round_robin(cells: dict[tuple[str, str], list[str]]) -> list[dict]:
    out = []
    for i in range(max(len(v) for v in cells.values())):
        for (tier, domain), tasks in cells.items():
            if i < len(tasks):
                out.append({"task": tasks[i], "tier": tier, "domain": domain})
    return out


def main() -> None:
    meta = pd.read_parquet(metadata_path())
    meta["tier"] = meta.task_complexity.str.split().str[0]
    validated = meta[meta.validation_status == "validated"]
    old_pool = set(json.loads(OLD_POOL.read_text())["ranked"])
    rng = random.Random(SEED)
    orders = {
        (tier, domain): cell_order(group, old_pool, rng)
        for tier in TIERS
        for domain, group in validated[validated.tier == tier].groupby("domain")
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name, lo, hi in (
        ("candidates.json", 0, PER_CELL),
        ("candidates_2.json", PER_CELL, PER_CELL + MORE_PER_CELL),
    ):
        candidates = round_robin({cell: order[lo:hi] for cell, order in orders.items()})
        record = {"seed": SEED, "per_cell": hi - lo, "offset": lo, "candidates": candidates}
        (OUT / name).write_text(json.dumps(record, indent=1))
        from_old = sum(c["task"] in old_pool for c in candidates)
        print(
            f"{name}: {len(candidates)} candidates in {len(orders)} cells, {from_old} from the v1.0 pool"
        )


if __name__ == "__main__":
    main()
