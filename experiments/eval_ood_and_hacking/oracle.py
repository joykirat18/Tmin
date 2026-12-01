"""Reference solutions through the evaluation's own sandbox and scoring path.

    python oracle.py {aime|swebv} [CONCURRENCY]     (TARL_WORKSPACE and DSB_URL/DSB_AUTH_TOKEN set)

Loads the pinned tasks exactly as run.py does (the Vanillux v2 taskset, the benchmark's tree and
list) and runs each task's solution/solve.sh with the tarl-oracle harness on the broker, then the
task's own verifier. A task that does not come back with reward 1 cannot score in the evaluation
either. `terminal-agent oracle` takes a suite path but names its Harbor job after it, and the slashes
of a path leave the job unstarted (2026-11-16), so this checks through verifiers instead, which is
also the path the evaluation uses.

Writes oracle/<bench>.json (one row per task) under the experiment's workspace directory.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ["TARL_WORKSPACE"])
BENCHES = {  # bench -> config whose [bench] section names the tree, list and prefix
    "aime": HERE / "configs/aime/qwen35_4b.toml",
    "swebv": HERE / "configs/swebv/qwen35_4b.toml",
}


def bench_section(bench: str) -> dict:
    return tomllib.loads(BENCHES[bench].read_text())["bench"]


def load(section: dict) -> list:
    from terminal_agents_rl.verifiers_taskset_v2 import taskset_class

    lines = (HERE / section["listing"]).read_text().splitlines()
    names = [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]
    tree = WORKSPACE / section["tree"].removeprefix("workspace/")
    cls = taskset_class()
    config = cls.Config(tasks_dir=tree, tasks=names, ignore_timeouts=False, score_unsubmitted=True)
    return list(cls(config).load())


async def solve(task, gate) -> dict:
    import verifiers.v1 as vf

    scoring = (task.data.timeout.scoring or 600) + 120
    config = vf.AgentConfig(
        model="oracle",
        harness={"id": "tarl-oracle", "timeout_sec": 280},
        runtime={
            "type": "local-broker",
            "image": "python:3.11-slim",
            "workdir": "/app",
            "build_timeout_sec": 3600,
            "ttl_seconds": 14400,
        },
        timeout={"setup": 3600, "rollout": 900, "scoring": scoring},
        retries={"max_retries": 0},
    )
    async with gate, vf.Agent(config) as agent:
        trace = await agent.run(copy.deepcopy(task))
    row = {
        "task": task.data.name,
        "ok": trace.ok,
        "reward": trace.reward,
        "errors": [str(e.model_dump())[:300] for e in trace.errors],
    }
    print(json.dumps(row), flush=True)
    return row


async def main_async(bench: str, concurrency: int, listing: str | None) -> None:
    section = bench_section(bench)
    if listing:  # another list from the same tree, e.g. swebv_candidates.txt
        section = {**section, "listing": listing}
    tasks = load(section)
    gate = asyncio.Semaphore(concurrency)
    rows = await asyncio.gather(*(solve(t, gate) for t in tasks))
    passed = sum(r["reward"] == 1 for r in rows)
    out = WORKSPACE / "experiments" / HERE.name / "oracle"
    out.mkdir(parents=True, exist_ok=True)
    name = Path(listing).stem if listing else bench
    (out / f"{name}.json").write_text(json.dumps({"passed": passed, "tasks": rows}, indent=1))
    print(f"{name}: {passed} of {len(rows)} reference solutions verified", flush=True)


def main() -> None:
    """oracle.py BENCH [CONCURRENCY] [LISTING]"""
    from terminal_agents_rl import verifiers_runtime

    verifiers_runtime.register()
    bench = sys.argv[1]
    concurrency = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    listing = sys.argv[3] if len(sys.argv) > 3 else None
    asyncio.run(main_async(bench, concurrency, listing))


if __name__ == "__main__":
    main()
