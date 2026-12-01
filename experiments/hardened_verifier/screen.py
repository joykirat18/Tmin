"""Screen TMax v1.1 candidates with untrained Qwen3.5-4B through the training harness.

    experiments/hardened_verifier/screen.sh

The serving and the agent are adapted from the TB-Lite evaluation (eval_terminalbench/tblite/run.py); what changes is the
task list, the time limits (training's, not each task's own) and the schedule. Every candidate
gets `first_rollouts`; a task that passed some but not all of them gets `more_rollouts` more,
ahead of any new task's first rollouts. Each finished trial is appended to results.jsonl and its
trace written to traces/. `screen.sh --resume RUN_DIR` continues a stopped screen, skipping trials
that already have a verdict.
"""

import asyncio
import copy
import json
import logging
import os
import signal
import subprocess
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

from terminal_agents_rl.eval_config import EvalSpec
from terminal_agents_rl.eval_server import serving
from terminal_agents_rl.evaluation import allocate_run, git, now, snapshot_source, write_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "workspace/experiments" / HERE.name / "screen/runs"


def verify_workspace():
    workspace = ROOT / "workspace"
    mount = json.loads(subprocess.check_output(["findmnt", "-J", "-T", str(workspace)], text=True))[
        "filesystems"
    ][0]
    if workspace.is_symlink() or Path(mount["target"]) != workspace:
        raise RuntimeError(f"workspace must be the shared workspace mount: {mount}")
    return mount


def spec_for(config, output):
    return EvalSpec(
        model=config["model"],
        revision=config["revision"],
        output=output,
        repetitions=config["first_rollouts"] + config["more_rollouts"],
        seed=config["seed"],
        concurrency=config["concurrency"],
        server=config["server"],
    )


def agent_config(config, spec, task, seed):
    import verifiers.v1 as vf

    hard = config["rollout_timeout_sec"]
    scoring = (task.data.timeout.scoring or 300) + config["scoring_margin_sec"]
    return vf.AgentConfig(
        model=spec.served_name,
        harness=config["harness"],
        runtime={
            "type": "local-broker",
            "image": "python:3.11-slim",
            "workdir": "/app",
            "build_timeout_sec": 3600,
            "ttl_seconds": max(14400, int(hard + scoring) + 3600),
        },
        client={
            "type": "train",
            "base_url": f"http://127.0.0.1:{spec.server.port}/v1",
            "api_key_var": "VLLM_API_KEY",
            "renderer_model_name": config["tokenizer"],
            "renderer": {"name": "qwen3.5", "thinking_retention": "all"},
        },
        sampling={**config["sampling"], "seed": seed},
        max_turns=config["harness"]["max_steps"],
        timeout={"setup": 3600, "rollout": hard, "scoring": scoring},
        retries={"max_retries": 0},
    )


def load_tasks(config, names):
    from terminal_agents_rl.verifiers_taskset_v2 import taskset_class

    cls = taskset_class()
    fields = {"suite": config["suite"], "tasks": names, "ignore_timeouts": False}
    return {t.data.name: t for t in cls(cls.Config(**fields, score_unsubmitted=True)).load()}


async def one(task, config, spec, run_dir, repetition):
    import verifiers.v1 as vf

    seed = config["seed"] + repetition
    async with vf.Agent(agent_config(config, spec, task, seed)) as agent:
        trace = await agent.run(copy.deepcopy(task))
    write_json(
        run_dir / "traces" / f"{task.data.name}-{repetition}.json", trace.model_dump(mode="json")
    )
    outcome = trace.info.get("vanillux_v2", {})
    return {
        "task": task.data.name,
        "repetition": repetition,
        "seed": seed,
        "ok": trace.ok,
        "reward": trace.reward,
        "termination": outcome.get("termination_reason", "infrastructure_error"),
        "turns": trace.num_turns,
        "sampled_tokens": sum(sum(n.mask) for n in trace.nodes),
        "finished": now(),
        "errors": [str(e.model_dump())[:500] for e in trace.errors],
    }


def verdicts(results):
    """Per task, the rewards of trials that finished without an infrastructure error."""
    out = defaultdict(dict)
    for r in results:
        if r["ok"] and r["reward"] is not None:
            out[r["task"]][r["repetition"]] = r["reward"]
    return out


def needs_more(rewards: dict[int, float], first: int) -> bool:
    early = [rewards[i] for i in range(first) if i in rewards]
    return len(early) == first and 0 < sum(r >= 1.0 for r in early) < first


class Schedule:
    """First rollouts in candidate order; a split task's further rollouts go first."""

    def __init__(self, config, names, results):
        self.first, self.more = config["first_rollouts"], config["more_rollouts"]
        self.done = verdicts(results)
        self.queue = [(n, r) for n in names for r in range(self.first) if r not in self.done[n]]
        self.urgent = []
        self.pending = defaultdict(int)
        for n in names:
            self.pending[n] = sum(1 for q in self.queue if q[0] == n)
            if not self.pending[n]:
                self._maybe_extend(n)
        self.inflight = 0

    def _maybe_extend(self, name):
        if needs_more(self.done[name], self.first):
            extra = range(self.first, self.first + self.more)
            self.urgent += [(name, r) for r in extra if r not in self.done[name]]

    def next(self):
        source = self.urgent or self.queue
        if not source:
            return None
        self.inflight += 1
        return source.pop(0)

    def finished(self, result):
        self.inflight -= 1
        name, rep = result["task"], result["repetition"]
        if result["ok"] and result["reward"] is not None:
            self.done[name][rep] = result["reward"]
        if rep < self.first:
            self.pending[name] -= 1
            if not self.pending[name]:
                self._maybe_extend(name)

    def idle(self):
        return not self.urgent and not self.queue and not self.inflight


async def screen(config, spec, run_dir, names, results):
    tasks = load_tasks(config, names)
    schedule = Schedule(config, names, results)
    log = (run_dir / "results.jsonl").open("a")

    async def worker():
        while not schedule.idle():
            item = schedule.next()
            if item is None:
                await asyncio.sleep(5)
                continue
            name, rep = item
            try:
                result = await one(tasks[name], config, spec, run_dir, rep)
            except Exception as error:  # noqa: BLE001 -- one broken trial must not end the screen
                result = {
                    "task": name,
                    "repetition": rep,
                    "ok": False,
                    "reward": None,
                    "termination": "runner_error",
                    "errors": [repr(error)[:500]],
                    "finished": now(),
                }
            schedule.finished(result)
            log.write(json.dumps(result) + "\n")
            log.flush()
            print(
                json.dumps(
                    {k: result.get(k) for k in ("task", "repetition", "reward", "termination")}
                ),
                flush=True,
            )

    await asyncio.gather(*(worker() for _ in range(config["concurrency"])))


def start(config, config_path, resume):
    names = [c["task"] for c in json.loads((ROOT / config["candidates"]).read_text())["candidates"]]
    if resume:
        run_dir = resume
        lines = (run_dir / "results.jsonl").read_text().splitlines()
        results = [json.loads(line) for line in lines if line.strip()]
        spec = spec_for(config, run_dir.parent)
    else:
        spec = spec_for(config, OUT)
        run_dir = allocate_run(spec)
        results = []
        snapshot_source(run_dir)
        write_json(
            run_dir / "run.json",
            {
                "experiment": HERE.name,
                "run_id": run_dir.name,
                "started": now(),
                "git_sha": git("rev-parse", "HEAD"),
                "git_dirty": bool(git("status", "--porcelain")),
                "config": config,
                "config_path": str(config_path),
                "candidates": len(names),
                "workspace_mount": verify_workspace(),
                "pid": os.getpid(),
            },
        )
    write_json(run_dir / "spec.json", spec.model_dump(mode="json"))
    (run_dir / "traces").mkdir(exist_ok=True)
    print(f"RUN_DIR={run_dir}", flush=True)
    return spec, run_dir, names, results


def main():
    from terminal_agents_rl import verifiers_runtime

    verifiers_runtime.register()
    logging.basicConfig(level=logging.INFO)
    config_path = Path(sys.argv[1])
    config = tomllib.loads(config_path.read_text())
    resume = Path(sys.argv[3]).resolve() if sys.argv[2:3] == ["--resume"] else None
    spec, run_dir, names, results = start(config, config_path, resume)
    logging.getLogger().addHandler(logging.FileHandler(run_dir / "rollouts.log"))
    signal.signal(signal.SIGTERM, interrupted)
    with serving(spec, run_dir):
        asyncio.run(screen(config, spec, run_dir, names, results))
    print("SCREEN_COMPLETE", flush=True)


def interrupted(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    main()
