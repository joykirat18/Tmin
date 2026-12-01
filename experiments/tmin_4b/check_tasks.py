"""Preflight for a run config: every task loads, and none is a known disk-filler.

    <prime-rl venv>/bin/python check_tasks.py [--config rl.toml] [--no-screen]

Loads the training tasks through the Vanillux v2 taskset exactly as the orchestrator will. Unless
``--no-screen`` (when the ZPD screen's outputs are not in this workspace), also checks them against
the ZPD screen's disk-fillers (a sandbox the broker host's disk guard removed) and its runtime
exclusions. Run it from third_party/prime-rl when the config's tasks_dir is relative.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCREEN = ROOT / "experiments/zpd_screen_4b"
THIRD = ROOT / "third_party"
sys.path[:0] = [
    str(ROOT / "src"),
    str(THIRD / "prime-rl/src"),
    str(THIRD / "prime-rl/deps/verifiers"),
    str(SCREEN),
]


def load(env: dict) -> int:
    from verifiers.v1.envs.single_agent import SingleAgentEnvConfig
    from verifiers.v1.utils.loaders import load_taskset

    from terminal_agents_rl import verifiers_runtime

    verifiers_runtime.register()
    agent = {k: env["agent"][k] for k in ("harness", "runtime")}
    config = SingleAgentEnvConfig.model_validate({"taskset": env["taskset"], "agent": agent})
    return len(list(load_taskset(config.taskset)))


def known_bad() -> set[str]:
    import summarize

    rows = [
        summarize.row(t, c)
        for t, c in summarize.tasks(
            [summarize.OUTPUT / "collections" / s for s in summarize.SHARDS]
        ).items()
    ]
    fillers = {r["task"] for r in rows if r["disk_cap_removals"]}
    excluded = set(json.loads((SCREEN / "manifests/excluded-runtime.json").read_text())["tasks"])
    return fillers | excluded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="rl.toml")
    parser.add_argument("--no-screen", action="store_true")
    args = parser.parse_args()
    config = tomllib.loads((HERE / args.config).read_text())
    env = config["orchestrator"]["train"]["source"][0]["env"]
    tasks = env["taskset"]["tasks"]
    loaded = load(env)
    bad = [] if args.no_screen else sorted(known_bad() & set(tasks))
    print(f"{args.config}: loaded {loaded} of {len(tasks)} tasks; known bad in list: {bad}")
    if loaded != len(tasks) or bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
