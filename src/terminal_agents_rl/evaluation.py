"""Run and report immutable Harbor evaluations from a single TOML configuration."""

import asyncio
import hashlib
import json
import signal
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from terminal_agents_rl import broker, suites
from terminal_agents_rl.eval_config import EvalSpec
from terminal_agents_rl.eval_server import serving

DATA = Path(__file__).parent / "eval_data" / "tblite.json"


def tasks_for(spec: EvalSpec) -> list[dict]:
    if spec.suite == "manifest":
        return _manifest_tasks(spec.tasks_file)
    if spec.suite == "dev:trivial":
        return [
            {"path": str(t.path.resolve()), "source": "dev"}
            for t in suites.get("dev:trivial").tasks
        ]
    tasks = _tblite_selection(spec.task_names)
    cache = spec.output.parent / "tasks"
    return [{**t, "download_dir": str(cache)} for t in tasks]


def _tblite_selection(names: list[str] | None) -> list[dict]:
    tasks = json.loads(DATA.read_text())["tasks"]
    if len(tasks) != 85 or len({t["path"] for t in tasks}) != 85:
        raise ValueError("TB-Lite evaluation requires the pinned 85-task manifest")
    if names is None:
        return tasks
    unknown = set(names) - {t["path"] for t in tasks}
    if unknown:
        raise ValueError(f"Unknown TB-Lite tasks: {sorted(unknown)}")
    return [t for t in tasks if t["path"] in names]


def _manifest_tasks(path: Path) -> list[dict]:
    """The task directories named by a committed manifest.

    The manifest holds ``{"tasks": [{"name": ..., "path": ..., ...}]}``. Paths
    are resolved against the manifest, so a tree living under the workspace can
    be named relative to the experiment that samples from it.

    Only the path is passed on, and deliberately not the name: Harbor refuses a
    task config carrying both, and takes the name from the directory. A manifest
    is free to record whatever else the experiment that wrote it needs -- which
    tier a task was drawn from, say -- and that stays in the manifest for the
    analysis to join against by directory name.
    """
    records = json.loads(path.read_text())["tasks"]
    tasks = []
    for record in records:
        directory = (path.parent / record["path"]).resolve()
        if not (directory / "task.toml").is_file():
            raise ValueError(f"manifest names {directory}, which is not a Harbor task directory")
        tasks.append({"path": str(directory)})
    return tasks


def harbor_config(spec: EvalSpec, run_dir: Path, repetition: int) -> dict:
    return {
        "job_name": f"repeat-{repetition + 1}",
        "jobs_dir": str(run_dir / "jobs"),
        "n_attempts": 1,
        "n_concurrent_trials": spec.concurrency,
        "retry": {"max_retries": 0},
        "metrics": [{"type": "mean"}],
        "environment": {"import_path": broker.IMPORT_PATH, "delete": True},
        "agents": [
            {
                "import_path": "terminal_agents_rl.eval_agent:EvaluationAgent",
                "model_name": spec.served_name,
                "kwargs": {
                    "api_base": f"http://127.0.0.1:{spec.server.port}",
                    "settings": spec.agent.model_dump(),
                    "seed": spec.seed + repetition,
                },
            }
        ],
        # Harbor 0.21 registers metrics for explicit task lists under "adhoc".
        # Named sources only get metrics through its dataset resolver. Preserve
        # dataset identity in spec/manifest while using the supported job bucket.
        "tasks": [{**task, "source": "adhoc"} for task in tasks_for(spec)],
    }


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git(*args: str) -> str:
    root = Path(__file__).resolve().parents[2]
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def allocate_run(spec: EvalSpec) -> Path:
    spec.output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sha = git("rev-parse", "--short", "HEAD")
    numbers = [
        int(p.name.split("_", 1)[0][1:]) for p in spec.output.glob("r[0-9][0-9][0-9][0-9]_*")
    ]
    for number in range(max(numbers, default=0) + 1, 100000):
        path = spec.output / f"r{number:04d}_{stamp}_{sha}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise RuntimeError("No unused run number")


def write_json(path: Path, data) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=str) + "\n")
    temporary.replace(path)


def snapshot_source(run_dir: Path) -> None:
    """Preserve the exact library and dependency inputs, including uncommitted code."""
    root = Path(__file__).resolve().parents[2]
    files = list((root / "src").rglob("*")) + [
        root / "pyproject.toml",
        root / "uv.lock",
    ]
    with tarfile.open(run_dir / "source.tar.gz", "w:gz") as archive:
        for path in files:
            if path.is_file() and "__pycache__" not in path.parts:
                archive.add(path, arcname=str(path.relative_to(root)))


async def prepare(spec: EvalSpec) -> None:
    from harbor.models.trial.config import TaskConfig
    from harbor.tasks.client import TaskClient

    tasks = [TaskConfig.model_validate(t) for t in tasks_for(spec)]
    await TaskClient().download_tasks(
        task_ids=[t.get_task_id() for t in tasks],
        output_dir=spec.output.parent / "tasks",
    )


def summarize(run_dir: Path, expected_tasks: list[str], repetitions: int) -> dict:
    reports = [
        _repeat_summary(run_dir / "jobs" / f"repeat-{n + 1}", expected_tasks)
        for n in range(repetitions)
    ]
    complete = all(r["complete"] for r in reports)
    rates = [r["accuracy"] for r in reports]
    return {
        "complete": complete,
        "repetitions": reports,
        "mean_accuracy": sum(rates) / len(rates) if complete else None,
    }


def _repeat_summary(job: Path, expected: list[str]) -> dict:
    outcomes = {}
    duplicates = []
    for path, result in _trial_results(job):
        name = result.get("task_name")
        if name in outcomes:
            duplicates.append(name)
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        outcomes[name] = {
            "reward": rewards.get("reward"),
            "error": result.get("exception_info"),
            "path": str(path),
        }
    missing = sorted(set(expected) - outcomes.keys())
    unexpected = sorted(set(outcomes) - set(expected), key=str)
    errors = {k: v for k, v in outcomes.items() if _invalid_outcome(v)}
    complete = not (missing or unexpected or errors or duplicates)
    passed = sum(v["reward"] == 1 for v in outcomes.values())
    return {
        "job": job.name,
        "complete": complete,
        "expected": len(expected),
        "finished": len(outcomes),
        "passed": passed,
        "accuracy": passed / len(expected) if complete else None,
        "missing": missing,
        "unexpected": unexpected,
        "duplicates": duplicates,
        "errors": errors,
        "outcomes": outcomes,
    }


def _trial_results(job: Path):
    for path in sorted(job.glob("*/result.json")):
        try:
            yield path, json.loads(path.read_text())
        except json.JSONDecodeError:
            # A live report can catch Harbor halfway through writing a result.
            # The expected task stays missing until its complete result is readable.
            continue


def _invalid_outcome(outcome: dict) -> bool:
    error_type = (outcome["error"] or {}).get("exception_type")
    # A task's wall-clock budget is part of the benchmark. Harbor still verifies
    # its filesystem after AgentTimeoutError, so retain that measured reward.
    reward = outcome["reward"]
    valid_reward = isinstance(reward, (int, float)) and 0 <= reward <= 1
    return not valid_reward or error_type not in (None, "AgentTimeoutError")


async def _jobs(spec: EvalSpec, run_dir: Path) -> None:
    monitor = asyncio.create_task(_monitor_memory(run_dir))
    try:
        await _repetitions(spec, run_dir)
    finally:
        monitor.cancel()
        await asyncio.gather(monitor, return_exceptions=True)


async def _monitor_memory(run_dir: Path) -> None:
    import psutil

    with (run_dir / "memory.jsonl").open("a", buffering=1) as log:
        while True:
            memory = psutil.virtual_memory()
            log.write(
                json.dumps(
                    {
                        "time": now(),
                        "host_available_bytes": memory.available,
                        "host_total_bytes": memory.total,
                        "driver_rss_bytes": psutil.Process().memory_info().rss,
                    }
                )
                + "\n"
            )
            await asyncio.sleep(30)


async def _repetitions(spec: EvalSpec, run_dir: Path) -> None:
    from harbor.job import Job
    from harbor.models.job.config import JobConfig

    for repetition in range(spec.repetitions):
        config = JobConfig.model_validate(harbor_config(spec, run_dir, repetition))
        job = await Job.create(config)
        await job.run()
        write_json(
            run_dir / "summary.json",
            summarize(run_dir, [Path(t["path"]).name for t in tasks_for(spec)], spec.repetitions),
        )


def run(spec: EvalSpec) -> Path:
    broker.health()
    run_dir = allocate_run(spec)
    (run_dir / "spec.json").write_text(spec.model_dump_json(indent=2))
    snapshot_source(run_dir)
    record = {
        "started_at": now(),
        "status": "preparing",
        "git_sha": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
        "argv": sys.argv,
        "spec": spec.model_dump(mode="json"),
        "task_manifest_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "versions": {name: version(name) for name in ("harbor", "vllm", "transformers", "httpx")},
    }
    write_json(run_dir / "run.json", record)
    print(f"Evaluation output: {run_dir}", flush=True)
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        asyncio.run(prepare(spec))
        record["status"] = "running"
        write_json(run_dir / "run.json", record)
        with serving(spec, run_dir):
            asyncio.run(_jobs(spec, run_dir))
        report = summarize(
            run_dir, [Path(t["path"]).name for t in tasks_for(spec)], spec.repetitions
        )
        record["status"] = "completed" if report["complete"] else "incomplete"
        if not report["complete"]:
            raise RuntimeError(
                f"Evaluation has missing or failed trials; see {run_dir}/summary.json"
            )
        return run_dir
    except BaseException as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        record["ended_at"] = now()
        write_json(run_dir / "run.json", record)
        write_json(
            run_dir / "summary.json",
            summarize(run_dir, [Path(t["path"]).name for t in tasks_for(spec)], spec.repetitions),
        )
        signal.signal(signal.SIGTERM, previous)


def _interrupt(signum, frame):
    raise KeyboardInterrupt
