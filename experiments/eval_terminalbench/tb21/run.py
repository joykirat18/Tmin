"""TerminalBench 2.1 (terminalbench:safe-lite) through the Vanillux v2 harness.

Adapted from the TB-Lite runner (../tblite/run.py). Changes from it: tasks are the 63 listed in
eval_data/terminalbench_safe_lite.txt, read from the pinned local tree instead of
a git clone, and trace files are named by the task's short name because TB 2.1
task names carry a "terminal-bench/" prefix.
"""

import asyncio
import copy
import hashlib
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

from score import score

from terminal_agents_rl.eval_config import EvalSpec
from terminal_agents_rl.eval_server import serving
from terminal_agents_rl.evaluation import allocate_run, git, now, snapshot_source, write_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# Outputs, weights and task trees live in the workspace named by TARL_WORKSPACE
# (run_one.sh defaults it to the repository's workspace/).
WORKSPACE = Path(os.environ["TARL_WORKSPACE"])
DISPOSABLE = {"overlay", "rootfs", "tmpfs"}
EXPERIMENT = f"{HERE.parent.name}/{HERE.name}"
LISTING = ROOT / "src/terminal_agents_rl/eval_data/terminalbench_safe_lite.txt"
PREFIX = "terminal-bench/"
# The v2 budget must end strictly before the task's hard agent timeout.
BUDGET_MARGIN_SEC = 5
# The outer scoring deadline sits this far past the task's own verifier timeout, so a
# hung verifier stops at its own limit and scores 0 (verifier_timeout) rather than being
# cancelled at the same instant and left without a verdict.
SCORING_MARGIN_SEC = 120


def verify_workspace():
    # The workspace may be a plain directory rather than a mount of its own. Refuse disposable
    # storage the way the training launchers do (one_pass_and_pool_size/run.sh).
    mount = json.loads(subprocess.check_output(["findmnt", "-J", "-T", str(WORKSPACE)], text=True))[
        "filesystems"
    ][0]
    if WORKSPACE.is_symlink() or not WORKSPACE.is_dir() or mount["fstype"] in DISPOSABLE:
        raise RuntimeError(f"workspace must be the persistent shared workspace: {mount}")
    return mount


def in_workspace(path):
    """A config path under `workspace/` resolved into the shared workspace."""
    return WORKSPACE / path.removeprefix("workspace/")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest_names(source):
    """The pinned task names, in the form the taskset reports them."""
    lines = [line.strip() for line in LISTING.read_text().splitlines()]
    names = [line for line in lines if line and not line.startswith("#")]
    if len(names) != source["tasks"] or len(set(names)) != len(names):
        raise ValueError(f"expected {source['tasks']} distinct tasks in {LISTING.name}")
    return names


def task_tree(source):
    """The TB 2.1 tree, downloaded once at the pinned revision into the shared workspace."""
    tree = in_workspace(source["tree"])
    if not (tree / "adaptive-rejection-sampler" / "task.toml").is_file():
        raise RuntimeError(f"TB 2.1 tree missing at {tree}; download revision {source['revision']}")
    return tree


def model_path(model):
    """A saved weights directory in the shared workspace, or a Hugging Face id."""
    return str(in_workspace(model)) if model.startswith("workspace/") else model


def output_dir(config, rerun=False):
    """`<arm>/runs/`, one arm per evaluated step."""
    return WORKSPACE / "experiments" / EXPERIMENT / config["arm"] / ("reruns" if rerun else "runs")


def prepare(config, config_path, mount, rerun_of=None):
    names = manifest_names(config["tb21"])
    tree = task_tree(config["tb21"])
    adapter = config.get("adapter")
    spec = EvalSpec(
        model=model_path(config["model"]),
        revision=config["revision"],
        output=output_dir(config, rerun=rerun_of is not None),
        adapter=ROOT / adapter if adapter else None,
        repetitions=config["repetitions"],
        seed=config["seed"],
        concurrency=config["concurrency"],
        server=config["server"],
    )
    if config["harness"]["context_window_tokens"] != spec.agent.context_length:
        raise ValueError("harness context window must match the server's configured context")
    if adapter:
        spec.adapter_config()
    run_dir = allocate_run(spec)
    if adapter:
        # Preserve the evaluated adapter with the run.
        shutil.copytree(spec.adapter, run_dir / "adapter")
        spec.adapter = run_dir / "adapter"
    write_json(run_dir / "spec.json", spec.model_dump(mode="json"))
    write_json(run_dir / "tasks.json", names)
    snapshot_source(run_dir)
    shutil.copytree(HERE, run_dir / "experiment", ignore=shutil.ignore_patterns("__pycache__"))
    provenance = {
        "pid": os.getpid(),
        "experiment": EXPERIMENT,
        "run_id": run_dir.name,
        "started": now(),
        "status": "starting",
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "config": config,
        "workspace_mount": mount,
        "config_path": str(config_path),
        "rerun_of": str(rerun_of) if rerun_of else None,
        "adapter_source": adapter,
        "adapter_sha256": digest(spec.adapter / "adapter_model.safetensors") if adapter else None,
        "tb21": {"revision": config["tb21"]["revision"], "tree": str(tree), "tasks": len(names)},
    }
    write_json(run_dir / "run.json", provenance)
    print(f"RUN_DIR={run_dir}", flush=True)
    return spec, run_dir, provenance, tree, names


def limits(config, task, smoke):
    """The task's own hard agent and scoring limits, and the v2 budget inside them."""
    if smoke:
        return 150, 90, config["fallback_scoring_timeout_sec"]
    hard = task.data.timeout.agent or config["fallback_agent_timeout_sec"]
    scoring = (
        task.data.timeout.scoring or config["fallback_scoring_timeout_sec"]
    ) + SCORING_MARGIN_SEC
    budget = hard - config["harness"]["cleanup_reserve_sec"] - BUDGET_MARGIN_SEC
    return hard, budget, scoring


def agent_config(config, spec, task, seed, smoke=False):
    import verifiers.v1 as vf

    hard, budget, scoring = limits(config, task, smoke)
    harness = dict(config["harness"], agent_budget_sec=budget)
    if smoke:
        harness.update(
            max_steps=8,
            final_response_sec=20,
            cleanup_reserve_sec=10,
            command_timeout_sec=10,
            context_warning_tokens=config["harness"]["context_window_tokens"] - 1,
        )
    return vf.AgentConfig(
        model=spec.served_name,
        harness=harness,
        # No cpu/memory: a task's declared resources apply and undeclared ones
        # stay unlimited, as in the Harbor broker evaluations.
        runtime={
            "type": "local-broker",
            "image": "python:3.11-slim",
            "workdir": "/app",
            "build_timeout_sec": 3600,
            "ttl_seconds": 14400,
        },
        client={
            "type": "train",
            "base_url": f"http://127.0.0.1:{spec.server.port}/v1",
            "api_key_var": "VLLM_API_KEY",
            "renderer_model_name": config["tokenizer"],
            # 27B configs name the qwen3.6 renderer in [renderer]; qwen3.5 otherwise.
            "renderer": config.get("renderer", {"name": "qwen3.5", "thinking_retention": "all"}),
        },
        sampling={**config["sampling"], "seed": seed},
        max_turns=harness["max_steps"],
        timeout={"setup": 3600, "rollout": hard, "scoring": scoring},
        retries={"max_retries": 0},
    )


def load_tasks(tree, names, smoke=False):
    from terminal_agents_rl.verifiers_taskset_v2 import taskset_class

    cls = taskset_class()
    if smoke:
        return list(cls(cls.Config(suite="dev:trivial", score_unsubmitted=True)).load())
    fields = {"tasks_dir": tree, "tasks": names, "ignore_timeouts": False}
    tasks = list(cls(cls.Config(**fields, score_unsubmitted=True)).load())
    if sorted(task.data.name for task in tasks) != sorted(PREFIX + name for name in names):
        raise RuntimeError("loaded TB 2.1 tasks differ from the pinned list")
    untimed = [task.data.name for task in tasks if task.data.timeout.agent is None]
    if untimed:
        raise RuntimeError(f"tasks without an agent timeout: {untimed}")
    return tasks


async def one(task, config, spec, run_dir, repetition, active, smoke=False):
    import verifiers.v1 as vf

    key = f"{task.data.name.removeprefix(PREFIX)}-{repetition}"
    seed = config["seed"] + repetition
    async with vf.Agent(agent_config(config, spec, task, seed, smoke)) as agent:
        trace = await agent.run(copy.deepcopy(task), on_trace=lambda t: active.update({key: t}))
    active.pop(key, None)
    directory = run_dir / ("smoke" if smoke else "traces")
    directory.mkdir(exist_ok=True)
    write_json(directory / f"{key}.json", trace.model_dump(mode="json"))
    outcome = trace.info.get("vanillux_v2", {})
    if smoke:
        verify_context_smoke(outcome, trace)
    result = {
        "task": task.data.name.removeprefix(PREFIX),
        "repetition": repetition,
        "seed": seed,
        "trace_id": trace.id,
        "ok": trace.ok,
        "reward": trace.reward,
        "termination": outcome.get("termination_reason", "infrastructure_error"),
        "submitted": outcome.get("submitted", False),
        "sampled_tokens": sum(sum(n.mask) for n in trace.nodes),
        "agent_timeout_sec": task.data.timeout.agent,
        "errors": [e.model_dump() for e in trace.errors],
        "audit": outcome,
    }
    print(json.dumps({k: v for k, v in result.items() if k not in ("audit", "errors")}), flush=True)
    return result


def verify_context_smoke(outcome, trace):
    checks = outcome.get("context", [])
    counted = [check["prompt_tokens"] for check in checks]
    actual = [call.usage.input_tokens for call in trace.calls if call.usage is not None]
    if not checks or counted != actual:
        raise RuntimeError(f"context preflight differs from model input: {counted} != {actual}")
    if sum(check["warning_issued"] for check in checks) != 1:
        raise RuntimeError("smoke must exercise exactly one context warning")


async def progress(active, results, names, config, run_dir):
    while True:
        write_json(
            run_dir / "progress.json",
            {
                "updated": now(),
                "score": score(results, names, config["repetitions"]),
                "active": {
                    key: {"turns": t.num_turns, "output_tokens": t.num_output_tokens}
                    for key, t in active.items()
                },
            },
        )
        await asyncio.sleep(15)


async def measured(config, spec, run_dir, tree, names, active, trials=None):
    results = []
    gate = asyncio.Semaphore(config["concurrency"])

    async def trial(task, repetition):
        async with gate:
            result = await one(task, config, spec, run_dir, repetition, active)
            results.append(result)
            write_json(run_dir / "results.json", results)
            write_json(run_dir / "score.json", score(results, names, config["repetitions"]))

    tasks = load_tasks(tree, names)
    write_json(run_dir / "task_hashes.json", {t.data.name: tree_digest(t) for t in tasks})
    pairs = [(task, rep) for rep in range(config["repetitions"]) for task in tasks]
    if trials is not None:
        # A rerun: only the trials of the original run that still have no verdict.
        pairs = [
            (task, rep)
            for task, rep in pairs
            if (task.data.name.removeprefix(PREFIX), rep) in trials
        ]
    watcher = asyncio.create_task(progress(active, results, names, config, run_dir))
    try:
        await asyncio.gather(*(trial(task, rep) for task, rep in pairs))
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)


def tree_digest(task):
    root = Path(task.data.task_dir)
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}


async def rollouts(config, spec, run_dir, provenance, tree, names, trials=None):
    active = {}
    for task in load_tasks(tree, names, smoke=True):
        result = await one(task, config, spec, run_dir, 0, active, smoke=True)
        # A plumbing check, not a capability check: the episode must run without
        # infrastructure errors (verify_context_smoke already checked accounting).
        passed = result["ok"] and result["sampled_tokens"]
        if not passed:
            raise RuntimeError(f"model-backed smoke failed: {result}")
    provenance["status"] = "running"
    provenance["smoke_passed"] = now()
    write_json(run_dir / "run.json", provenance)
    print(f"SMOKE_PASSED: starting {len(names)} tasks x {config['repetitions']}", flush=True)
    await measured(config, spec, run_dir, tree, names, active, trials)


def main():
    from terminal_agents_rl import eval_rerun, verifiers_runtime

    verifiers_runtime.register()
    logging.basicConfig(level=logging.INFO)
    config_path = Path(sys.argv[1])
    config = tomllib.loads(config_path.read_text())
    # `--rerun RUN_DIR` reruns that finished run's trials that have no verdict.
    rerun_of = Path(sys.argv[3]).resolve() if sys.argv[2:3] == ["--rerun"] else None
    trials = set(eval_rerun.pending(rerun_of)) if rerun_of else None
    if trials == set():
        print(f"nothing to rerun in {rerun_of}", flush=True)
        return
    spec, run_dir, provenance, tree, names = prepare(
        config, config_path, verify_workspace(), rerun_of
    )
    logging.getLogger().addHandler(logging.FileHandler(run_dir / "rollouts.log"))
    provenance["packages"] = {name: version(name) for name in ("vllm", "verifiers", "torch")}
    write_json(run_dir / "run.json", provenance)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        with serving(spec, run_dir):
            asyncio.run(rollouts(config, spec, run_dir, provenance, tree, names, trials))
        provenance["status"] = "complete"
    except BaseException as error:
        provenance.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        provenance["ended"] = now()
        results_file = run_dir / "results.json"
        if rerun_of and results_file.exists():
            spliced = eval_rerun.splice(rerun_of, json.loads(results_file.read_text()))
            write_json(run_dir / "spliced_results.json", spliced)
            write_json(run_dir / "spliced_score.json", score(spliced, names, config["repetitions"]))
        if results_file.exists() and not rerun_of:
            final = score(json.loads(results_file.read_text()), names, config["repetitions"])
            provenance["score"] = {k: final[k] for k in ("pass_at_1", "mean_reward", "completed")}
        write_json(run_dir / "run.json", provenance)


def interrupted(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    main()
