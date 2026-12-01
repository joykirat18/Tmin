"""Run each task's reference solution and check that the verifier agrees.

Harbor ships an ``oracle`` agent that, instead of calling a model, executes the
task's own ``solution/`` script. Running it answers two questions at once: are
these tasks well-formed (every reward should come back 1.0), and does the whole
sandbox path -- Harbor, the broker, Docker on the host -- actually work?

That makes it the cheapest possible smoke test before spending GPU time, and the
first thing to run when a training run reports suspiciously uniform rewards.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from pydantic import BaseModel

from terminal_agents_rl import broker
from terminal_agents_rl.settings import settings
from terminal_agents_rl.suites import TaskSuite


class TrialOutcome(BaseModel):
    """What the verifier said about one task after the oracle solved it."""

    task: str
    reward: float | None = None

    @property
    def passed(self) -> bool:
        return self.reward == 1.0


class OracleReport(BaseModel):
    """The result of running the oracle over a whole suite."""

    suite: str
    outcomes: list[TrialOutcome]
    jobs_dir: Path
    log: str

    @property
    def failures(self) -> list[TrialOutcome]:
        return [outcome for outcome in self.outcomes if not outcome.passed]

    @property
    def healthy(self) -> bool:
        """Every selected task solved and verified. Anything else needs a human."""
        return bool(self.outcomes) and not self.failures


def run(suite: TaskSuite, *, concurrency: int = 4, timeout_sec: float = 1800.0) -> OracleReport:
    """Solve every task in *suite* with its own reference solution, through the broker."""
    broker.health()
    jobs_dir = settings().prepare().trials_dir / f"oracle-{suite.name.replace(':', '-')}"
    config_path = jobs_dir / "harbor.json"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(_harbor_config(suite, jobs_dir, concurrency), indent=2))

    completed = subprocess.run(
        [sys.executable, "-m", "harbor.cli.main", "run", "--config", str(config_path), "--yes"],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    return OracleReport(
        suite=suite.name,
        outcomes=_collect_outcomes(jobs_dir),
        jobs_dir=jobs_dir,
        log=completed.stdout + completed.stderr,
    )


def _harbor_config(suite: TaskSuite, jobs_dir: Path, concurrency: int) -> dict:
    return {
        "job_name": f"oracle-{suite.name.replace(':', '-')}",
        "jobs_dir": str(jobs_dir),
        "n_attempts": 1,
        "n_concurrent_trials": concurrency,
        # The harbor CLI runs in a subprocess where `broker.register()` has not run,
        # so name the environment class the way Harbor natively resolves it.
        "environment": {"import_path": broker.IMPORT_PATH},
        "agents": [{"name": "oracle"}],
        "datasets": [{"path": suite.root, "task_names": [task.name for task in suite.tasks]}],
    }


def _collect_outcomes(jobs_dir: Path) -> list[TrialOutcome]:
    """Read the reward each trial recorded, keeping the most recent run of each task.

    Harbor writes one ``result.json`` per trial plus a job-level summary that has
    no ``task_name``; only the former describe a task.
    """
    outcomes: dict[str, TrialOutcome] = {}
    for result_path in sorted(jobs_dir.rglob("result.json"), key=lambda p: p.stat().st_mtime):
        result = json.loads(result_path.read_text())
        task = result.get("task_name")
        if task is None:
            continue
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        outcomes[task] = TrialOutcome(
            task=task, reward=float(next(iter(rewards.values()))) if rewards else None
        )
    return [outcomes[name] for name in sorted(outcomes)]
