"""Strict project-owned Harbor scoring; preserve the framework's numeric/error contract."""

import asyncio
import logging
import math
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

from verifiers.v1.runtimes import Runtime
from verifiers.v1.runtimes.base import ProgramResult
from verifiers.v1.tasksets.harbor.taskset import HarborTask, resolve_env
from verifiers.v1.trace import Trace

from terminal_agents_rl.verifier_result import (
    INFO_KEY,
    MAX_REWARD_BYTES,
    RewardSource,
    Scores,
    VerifierRecord,
    parse_reward,
)

logger = logging.getLogger(__name__)
# How the broker reports a command stopped at its timeout (exit status 124).
_TIMED_OUT = "Command timed out after"
_SELECT_REWARD = (
    "cd /logs/verifier || exit 2; "
    "if [ -e reward.json ] || [ -L reward.json ]; then printf reward.json; "
    "elif [ -e reward.txt ] || [ -L reward.txt ]; then printf reward.txt; "
    "else exit 2; fi"
)
_DIAGNOSE = "df -Pk / /tmp /logs/verifier 2>&1; ls -la /logs/verifier 2>&1"


class MissingReward(ValueError):
    """test.sh finished without leaving a reward value in /logs/verifier.

    On 2026-10-03 nine TB 2.1 trials ran pytest to a clear result and exited zero,
    yet left reward.txt empty or absent, in bursts; the agent never touched /logs.
    """


@dataclass
class _Attempt:
    result: ProgramResult
    timed_out: bool = False
    source: RewardSource | None = None
    scores: Scores | None = None
    error: Exception | None = None


async def _source(runtime: Runtime) -> RewardSource:
    selection = await runtime.run(["sh", "-c", _SELECT_REWARD], {})
    if selection.exit_code or selection.stdout not in ("reward.json", "reward.txt"):
        raise MissingReward("verifier did not produce an accessible reward artifact")
    return "reward.json" if selection.stdout == "reward.json" else "reward.txt"


async def _read_scores(runtime: Runtime, source: RewardSource) -> Scores:
    payload = await runtime.read(f"/logs/verifier/{source}", max_bytes=MAX_REWARD_BYTES)
    if not payload.strip():
        raise MissingReward(f"verifier left an empty {source}")
    return parse_reward(payload, source)


async def _diagnose(runtime: Runtime) -> str:
    try:
        probe = await runtime.run(["sh", "-c", _DIAGNOSE], {})
    except Exception as error:
        return f"diagnostics failed: {type(error).__name__}: {error}"
    return (probe.stdout + probe.stderr)[-4000:]


def verifier_timeout(data) -> float | None:
    """The task's own ``[verifier].timeout_sec``.

    verifiers' Harbor taskset drops declared timeouts by default
    (``ignore_timeouts``), which leaves ``timeout.scoring`` empty, so fall back to
    reading the task's ``task.toml``. Reading it here, rather than restoring
    ``timeout.scoring``, leaves the run's outer scoring deadline as configured.
    """
    if data.timeout.scoring is not None:
        return data.timeout.scoring
    if not data.task_dir:
        return None
    try:
        declared = tomllib.loads((Path(data.task_dir) / "task.toml").read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return None
    return declared.get("verifier", {}).get("timeout_sec")


def _reward_value(scores: Scores, trace: Trace) -> Scores:
    if isinstance(scores, dict) and "reward" in scores:
        trace.record_metrics({key: value for key, value in scores.items() if key != "reward"})
        return {"reward": scores["reward"]}
    return scores


class StrictHarborTask(HarborTask):
    """Inherit staging and lifecycle behavior, replace only lossy verifier execution."""

    @property
    def key(self) -> str:
        """The task's name, which identifies it in curriculum checkpoints.

        verifiers defaults ``key`` to a hash of the whole task record, which
        holds the absolute ``task_dir`` and image path and the task's position
        in the loaded list. A pool checkpoint keyed that way only resumes from
        the checkout that wrote it.
        """
        if not self.data.name:
            raise ValueError(f"Harbor task at {self.data.task_dir} has no name")
        return self.data.name

    async def _attempt(self, runtime: Runtime, limit: float | None) -> _Attempt:
        result = await runtime.run(
            ["bash", "/tests/test.sh"],
            resolve_env(self.data.verifier_env),
            timeout_sec=math.ceil(limit) if limit else None,
        )
        attempt = _Attempt(result)
        if limit and result.exit_code == 124 and result.stderr.startswith(_TIMED_OUT):
            attempt.timed_out = True
            return attempt
        try:
            attempt.source = await _source(runtime)
            attempt.scores = await _read_scores(runtime, attempt.source)
        except Exception as error:
            attempt.error = error
        return attempt

    async def run_verifier(self, runtime: Runtime, trace: Trace) -> Scores:
        started = time.monotonic()
        record = VerifierRecord(status="running")
        trace.info[INFO_KEY] = record.model_dump(mode="json")
        # The task's own `[verifier].timeout_sec`. Without it the broker runs a hung
        # verifier until its HTTP client gives up, and the episode gets no verdict.
        limit = verifier_timeout(self.data)
        try:
            attempt = await self._attempt(runtime, limit)
            if isinstance(attempt.error, MissingReward):
                # Run test.sh once more in the same sandbox, after noting why it may
                # have failed to write. A second miss is reported as before.
                diagnostics = await _diagnose(runtime)
                record = record.model_copy(update={"attempts": 2, "retry_diagnostics": diagnostics})
                attempt = await self._attempt(runtime, limit)
            result = attempt.result
            record = record.model_copy(
                update={
                    "exit_code": result.exit_code,
                    "stdout_tail": result.stdout[-4000:],
                    "stderr_tail": result.stderr[-4000:],
                    "reward_source": attempt.source,
                }
            )
            if attempt.timed_out:
                # Harbor and Terminal-Bench score a verifier that overruns its
                # timeout as a failure; usually the agent left a program that hangs.
                record = record.model_copy(
                    update={"status": "completed", "reason": "verifier_timeout"}
                )
                return 0.0
            if attempt.error is not None:
                raise attempt.error
            value = _reward_value(attempt.scores, trace)
            record = record.model_copy(update={"status": "completed"})
            return value
        except asyncio.CancelledError:
            record = record.model_copy(update={"status": "cancelled", "reason": "cancelled"})
            raise
        except Exception as error:
            record = record.model_copy(update={"status": "failed", "reason": type(error).__name__})
            raise
        finally:
            record = record.model_copy(update={"duration_sec": time.monotonic() - started})
            trace.info[INFO_KEY] = record.model_dump(mode="json")
            logger.info(
                "Verifier finished task=%s status=%s exit_code=%s duration_sec=%.3f",
                self.data.name,
                record.status,
                record.exit_code,
                record.duration_sec,
            )
