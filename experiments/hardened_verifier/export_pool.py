"""Write the run's task pool as one self-documenting JSON file for use outside this repository.

    uv run --with pandas --with pyarrow python \
        experiments/hardened_verifier/export_pool.py

The file carries the dataset and revision the task IDs refer to, how the tasks were chosen, the
order and sampler settings the run draws them with, a definition of every field, and the tasks in
rank order with their TMax labels and screen results. It refuses to write if rl.toml's task list
differs from selection.json. Output: <experiment workspace>/export/tmax_v11_4b_pool.json.
"""

import datetime
import json
import subprocess
import tomllib
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = REPO / "workspace/experiments" / HERE.name
OLD_POOL = REPO / "workspace/experiments/unhardened_verifier_stage1/selection.json"
HARBOR = ("TMaxxx/tmax-13k-v1.1-harbor", "5305c26042bf4c312fe24cb1b6e3191a0057040a")
METADATA = ("TMaxxx/tmax-13k-v1.1-metadata", "bd6aa1e576948162025249e9bcd0401a73573f98")

SAMPLER_FIELDS = {
    "type": "streaming_pool: a small active set refilled from the ranked list",
    "active": "tasks in the pool at once",
    "graduate_above": "a task leaves when its recency-weighted pass rate exceeds this",
    "retire_below": "a task leaves when its recency-weighted pass rate falls below this",
    "min_trials": "rollouts before a task may graduate or retire",
    "max_trials": "a task leaves after this many rollouts (6 visits of 16)",
    "decay": "weight of each older group relative to the next newer one",
    "shuffle": "false: replacements are drawn in rank order",
    "seed": "seed for choosing among the active tasks",
}
TASK_FIELDS = {
    "rank": "1-based position in the order the run draws tasks",
    "task_id": "TMax task ID: the directory name in the Harbor dataset and task_id in the metadata",
    "task_complexity": "TMax generator label: short, moderate, complex or intricate",
    "domain": "TMax v1.1 domain (9 values)",
    "skill_type": "TMax v1.1 skill type",
    "primitive_skills": "TMax v1.1 primitive skills (3-5 per task)",
    "screen.rollouts": "screen rollouts that finished without an infrastructure error",
    "screen.passes": "of those, how many the verifier passed (reward >= 1.0)",
    "screen.pass_rate": "passes / rollouts",
    "in_unhardened_pool": "whether the task was in the 611-task TMax v1.0 (TMax-Unhardened) 4B pool of unhardened_verifier_stage1",
    "batch": "candidate batch the task was screened in: 1 (ranks 1-342) or 2 (ranks 343-472)",
}
FIRST_BATCH = 342


def metadata() -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        METADATA[0],
        "data/train-00000-of-00001.parquet",
        repo_type="dataset",
        revision=METADATA[1],
    )
    return pd.read_parquet(path).set_index("task_id")


def task_rows(selection: dict, meta: pd.DataFrame, old: set[str]) -> list[dict]:
    rows = []
    for rank, task in enumerate(selection["ranked"], 1):
        evidence, labels = selection["evidence"][task], meta.loc[task]
        rollouts, passes = evidence["rollouts_passes"]
        skills = labels.primitive_skills
        rows.append(
            {
                "rank": rank,
                "task_id": task,
                "task_complexity": evidence["tier"],
                "domain": evidence["domain"],
                "skill_type": labels.skill_type,
                "primitive_skills": json.loads(skills) if isinstance(skills, str) else list(skills),
                "screen": {
                    "rollouts": int(rollouts),
                    "passes": int(passes),
                    "pass_rate": round(passes / rollouts, 4),
                },
                "in_unhardened_pool": task in old,
                "batch": 1 if rank <= FIRST_BATCH else 2,
            }
        )
    return rows


def order_section(rl: dict, source: dict) -> dict:
    sampler = source["curriculum"]["sampler"]
    return {
        "meaning": "tasks[] is in rank order, round-robin across the 36 task_complexity x domain "
        "cells within each batch, so every prefix of a batch is balanced. Keep the order to "
        "reproduce the run.",
        "how_the_run_uses_it": "The first `active` tasks start in the pool. Each time a task "
        "leaves, the next task by rank takes its place. Which active task is drawn next is random "
        "(seeded). Once the list is used up, the pool keeps serving its active tasks. The run drew "
        "from batch 1 alone until update 160; batch 2 was then appended after it.",
        "sampler": sampler,
        "sampler_fields": SAMPLER_FIELDS,
        "rollouts_per_visit": rl["orchestrator"]["group_size"],
        "tasks_per_update": rl["orchestrator"]["batch_size"] // rl["orchestrator"]["group_size"],
        "updates": rl["max_steps"],
        "model": rl["model"]["name"],
    }


def selection_section(screen: dict, batches: list[dict]) -> dict:
    harness = screen["harness"]
    first, second = batches
    return {
        "candidates": "Tasks with validation_status = 'validated' in the v1.1 metadata, ordered "
        "within each task_complexity x domain cell with TMax v1.0 pool tasks first, then the others, "
        f"each group shuffled with seed {first['seed']}. Batch 1 takes the first "
        f"{first['per_cell']} of each cell ({len(first['candidates'])} candidates); batch 2 the "
        f"next {second['per_cell']} ({len(second['candidates'])} candidates). Kept tasks keep "
        "their candidate order, batch 1 before batch 2.",
        "screen_model": f"{screen['model']}@{screen['revision']} (untrained)",
        "screen_rollouts": f"{screen['first_rollouts']} per task, then {screen['more_rollouts']} more "
        "if the first ones were split (some passes, some failures)",
        "screen_settings": {
            "harness": harness["id"],
            "max_turns": harness["max_steps"],
            "context_window_tokens": harness["context_window_tokens"],
            "command_timeout_sec": harness["command_timeout_sec"],
            "agent_budget_sec": harness["agent_budget_sec"],
            "rollout_timeout_sec": screen["rollout_timeout_sec"],
            "temperature": screen["sampling"]["temperature"],
            "max_tokens_per_response": screen["sampling"]["max_tokens"],
        },
        "kept_if": "pass_rate between 1/8 and 6/8 over rollouts without an infrastructure error, "
        "with at least 6 such rollouts",
    }


def main() -> None:
    selection = json.loads((OUT / "selection.json").read_text())
    rl = tomllib.loads((HERE / "rl.toml").read_text())
    source = rl["orchestrator"]["train"]["source"][0]
    if source["env"]["taskset"]["tasks"] != selection["ranked"]:
        raise ValueError("rl.toml's task list differs from selection.json")
    screen = tomllib.loads((HERE / "screen.toml").read_text())
    batches = [json.loads((OUT / n).read_text()) for n in ("candidates.json", "candidates_2.json")]
    old = set(json.loads(OLD_POOL.read_text())["ranked"])
    tasks = task_rows(selection, metadata(), old)
    frame = pd.DataFrame(tasks)
    document = {
        "name": "tmax-v1.1-qwen35-4b-pool-rotation",
        "version": 1,
        "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "description": f"{len(tasks)} TMax v1.1 tasks that untrained Qwen3.5-4B solves sometimes "
        "(1/8 to 6/8 of rollouts), balanced across task complexity x domain and ranked for a "
        "streaming pool that draws in order.",
        "dataset": {
            "harbor_tasks": {
                "repo": HARBOR[0],
                "revision": HARBOR[1],
                "task_dir": "tasks.zip/<task_id>/",
            },
            "metadata": {"repo": METADATA[0], "revision": METADATA[1], "join_key": "task_id"},
            "loader_changes": 'Before loading, two task.toml fields are dropped: `user = "root"` '
            "under [agent] and [verifier] (the image already runs as root), and the [task] table, "
            "so a task is named by its directory. Instructions, environments and verifiers are "
            "unchanged.",
        },
        "order": order_section(rl, source),
        "selection": selection_section(screen, batches),
        "fields": TASK_FIELDS,
        "summary": {
            "tasks": len(tasks),
            "by_task_complexity": frame.task_complexity.value_counts().to_dict(),
            "by_domain": frame.domain.value_counts().to_dict(),
            "median_screen_pass_rate": float(frame.screen.map(lambda s: s["pass_rate"]).median()),
            "from_unhardened_pool": int(frame.in_unhardened_pool.sum()),
            "by_batch": frame.batch.value_counts().sort_index().to_dict(),
        },
        "provenance": {
            "experiment": f"experiments/{HERE.name}",
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "screen_runs": [r.split("workspace/", 1)[-1] for r in selection["screens"]],
            "training_config": f"experiments/{HERE.name}/rl.toml (env.taskset.tasks: same list, same order)",
        },
        "tasks": tasks,
    }
    (OUT / "export").mkdir(exist_ok=True)
    path = OUT / "export" / "tmax_v11_4b_pool.json"
    path.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {path}: {len(tasks)} tasks")


if __name__ == "__main__":
    main()
