"""Render the 27B run config: the 790-task pool run's recipe on the 27B ZPD pool.

    python experiments/tmin_27b/make_pool.py     # pool json
    python experiments/tmin_27b/make_config.py   # rl.toml, tasks.txt

Tasks are ``pool/tmax_v11_27b_pool.json``'s ``tasks[]`` in rank order. The screen already ran
without the SIF-image tasks and the known disk-fillers, so nothing is left out here. The sampler
is the pool's ``order.sampler``, which make_pool.py copies from the 4B pool unchanged.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
POOL = HERE / "pool/tmax_v11_27b_pool.json"
TEMPLATE = HERE / "rl.template.toml"
ROOT = HERE.parents[1]
# The converted TMax v1.1 tree (zpd_screen_4b/convert.py), checked here under TARL_WORKSPACE.
WORKSPACE = Path(os.environ.get("TARL_WORKSPACE", ROOT / "workspace"))
TASKS_DIR = WORKSPACE / "corpora/tmax-13k-v1.1/tarl-tasks"
# What the config names: prime-rl runs the orchestrator from third_party/prime-rl, so this is
# <repo>/workspace/corpora/...; set TARL_TASKS_DIR to an absolute path if the workspace is elsewhere.
CONFIG_TASKS_DIR = os.environ.get(
    "TARL_TASKS_DIR", "../../workspace/corpora/tmax-13k-v1.1/tarl-tasks"
)
MODEL = "Qwen/Qwen3.6-27B"
REVISION = "8f33b98937c6031bb49e713dee3e8e185aafd26f"


def render(pool: dict, template: str) -> tuple[str, list[str]]:
    if (pool["model"]["name"], pool["model"]["revision"]) != (MODEL, REVISION):
        raise ValueError("pool was screened with a different model revision")
    tasks = [t["task_id"] for t in sorted(pool["tasks"], key=lambda t: t["rank"])]
    if len(tasks) != len(set(tasks)):
        raise ValueError("pool repeats a task")
    missing = [t for t in tasks if not (TASKS_DIR / t).is_dir()]
    if missing:
        raise ValueError(f"{len(missing)} pool tasks missing from {TASKS_DIR}: {missing[:3]}")
    sampler = pool["order"]["sampler"]
    listing = "[\n" + "".join(f'    "{task}",\n' for task in tasks) + "]"
    text = template.format(
        tasks=listing,
        n=len(tasks),
        tasks_dir=CONFIG_TASKS_DIR,
        model=MODEL,
        active=sampler["active"],
        graduate_above=sampler["graduate_above"],
        retire_below=sampler["retire_below"],
        min_trials=sampler["min_trials"],
        max_trials=sampler["max_trials"],
        decay=sampler["decay"],
        seed=sampler["seed"],
    )
    return text, tasks


def main() -> None:
    text, tasks = render(json.loads(POOL.read_text()), TEMPLATE.read_text())
    (HERE / "rl.toml").write_text(text)
    (HERE / "tasks.txt").write_text("".join(f"{t}\n" for t in tasks))
    print(f"rl.toml: {len(tasks)} tasks, model {MODEL}@{REVISION[:8]}")


if __name__ == "__main__":
    main()
