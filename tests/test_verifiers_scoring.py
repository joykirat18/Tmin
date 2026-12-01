"""Exercise strict reward hooks through the actual task scoring boundary."""

import asyncio
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("verifiers.v1")

from verifiers.v1.episode import Episode, WireEpisode
from verifiers.v1.errors import SandboxError, TaskError
from verifiers.v1.runtimes import Runtime
from verifiers.v1.runtimes.base import ProgramResult

from terminal_agents_rl.vanillux_v2_budget import INFO_KEY as SUBMISSION_KEY
from terminal_agents_rl.verifier_result import INFO_KEY, VerifierRecord
from terminal_agents_rl.verifiers_collection import assess_episode
from terminal_agents_rl.verifiers_scoring import StrictHarborTask
from terminal_agents_rl.verifiers_taskset import taskset_class
from terminal_agents_rl.verifiers_taskset_v2 import taskset_class as v2_taskset_class


def episode() -> Episode:
    return Episode.model_validate(
        {
            "task": {"type": "HarborTask", "data": {"prompt": "test"}},
            "ok": True,
            "traces": [
                {
                    "task": {"type": "HarborTask", "data": {"prompt": "test"}},
                    "agent": {"config": {}},
                    "ok": True,
                    "info": {
                        SUBMISSION_KEY: {"submitted": True, "termination_reason": "submitted"}
                    },
                }
            ],
        }
    )


def runtime(payload: bytes, source: str = "reward.txt", exit_code: int = 0) -> AsyncMock:
    return scripted([payload], source, exit_code)


def scripted(payloads: list[bytes], source: str = "reward.txt", exit_code: int = 0) -> AsyncMock:
    """A sandbox whose test.sh leaves each payload in turn; the last one repeats."""
    box = AsyncMock(spec=Runtime)

    async def run(argv, env, **kwargs):
        if argv == ["bash", "/tests/test.sh"]:
            return ProgramResult(exit_code=exit_code, stdout="output", stderr="diagnostics")
        if "df -Pk" in argv[-1]:
            return ProgramResult(exit_code=0, stdout="Filesystem 1024-blocks Used", stderr="")
        return ProgramResult(exit_code=0, stdout=source, stderr="")

    box.run.side_effect = run
    box.read.side_effect = lambda *args, **kwargs: (
        payloads.pop(0) if len(payloads) > 1 else payloads[0]
    )
    return box


def selected(v2: bool, monkeypatch: pytest.MonkeyPatch) -> StrictHarborTask:
    cls = v2_taskset_class() if v2 else taskset_class()
    task = next(cls(cls.Config(suite="dev:trivial")).load())
    assert isinstance(task, StrictHarborTask)
    monkeypatch.setattr(task, "stage_tests", AsyncMock())
    return task


def describe_strict_task_scoring():
    @pytest.mark.parametrize("v2", [False, True])
    @pytest.mark.parametrize("exit_code", [0, 1])
    def it_keeps_valid_zero_even_when_the_test_runner_exits_nonzero(
        v2: bool, exit_code: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        task = selected(v2, monkeypatch)
        value = episode()
        box = runtime(b"0", exit_code=exit_code)
        asyncio.run(task.score(value.traces[0], box))
        reward = value.traces[0].rewards["solved"]
        assert reward is not None and reward.score == 0
        assessment = assess_episode(WireEpisode.model_validate(value.model_dump()))
        assert assessment.reward == 0
        assert assessment.verifier is not None
        assert assessment.verifier.status == "completed"
        assert assessment.verifier.exit_code == exit_code

    @pytest.mark.parametrize("v2", [False, True])
    @pytest.mark.parametrize(
        "failure", ["empty", "malformed_json", "missing", "unreadable", "exec"]
    )
    def it_propagates_scoring_errors_without_recording_a_zero(
        v2: bool, failure: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        task = selected(v2, monkeypatch)
        value = episode()
        box = runtime(b"")
        if failure == "malformed_json":
            box = runtime(b"{broken", "reward.json")
        elif failure == "missing":
            box.run.side_effect = lambda argv, env, **kwargs: (
                ProgramResult(exit_code=127, stdout="", stderr="missing program")
                if argv == ["bash", "/tests/test.sh"]
                else ProgramResult(exit_code=2, stdout="", stderr="")
            )
        elif failure == "unreadable":
            box.read.side_effect = SandboxError("read failed")
        elif failure == "exec":
            box.run.side_effect = SandboxError("sandbox disconnected")
        with pytest.raises((TaskError, SandboxError)):
            asyncio.run(task.score(value.traces[0], box))
        assert value.traces[0].rewards["solved"] is None
        record = VerifierRecord.model_validate(value.traces[0].info[INFO_KEY])
        assert record.status == "failed"
        assert record.duration_sec is not None
        # Never try text after invalid JSON; an empty or absent reward is read again
        # only after test.sh runs a second time.
        assert box.read.await_count <= 2

    @pytest.mark.parametrize("v2", [False, True])
    def it_scores_a_verifier_that_overruns_its_task_timeout_as_a_failure(
        v2: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The taskset drops declared timeouts by default; the verifier's still applies.
        task = selected(v2, monkeypatch)
        assert task.data.timeout.scoring is None
        value = episode()
        box = AsyncMock(spec=Runtime)
        box.run.return_value = ProgramResult(
            exit_code=124, stdout="", stderr="Command timed out after 60s.\n"
        )
        asyncio.run(task.score(value.traces[0], box))
        assert box.run.await_args.kwargs["timeout_sec"] == 60
        assert box.run.await_count == 1
        reward = value.traces[0].rewards["solved"]
        assert reward is not None and reward.score == 0
        record = VerifierRecord.model_validate(value.traces[0].info[INFO_KEY])
        assert (record.status, record.reason, record.exit_code) == (
            "completed",
            "verifier_timeout",
            124,
        )

    def it_reads_the_reward_when_a_test_runner_itself_exits_124(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        task = selected(True, monkeypatch)
        value = episode()
        asyncio.run(task.score(value.traces[0], runtime(b"1", exit_code=124)))
        assert value.traces[0].rewards["solved"].score == 1

    def it_preserves_json_metrics_and_named_rewards(monkeypatch: pytest.MonkeyPatch) -> None:
        task = selected(False, monkeypatch)
        trace = episode().traces[0]
        asyncio.run(task.score(trace, runtime(b'{"reward":0.5,"accuracy":0.75}', "reward.json")))
        assert trace.reward == 0.5
        assert trace.metrics["accuracy"] == 0.75
        trace = episode().traces[0]
        asyncio.run(task.score(trace, runtime(b'{"a":0.2,"b":0.3}', "reward.json")))
        assert trace.reward == 0.5
        assert set(trace.rewards) == {"a", "b"}

    def it_records_non_submission_as_skipped_without_executing_verification(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        task = selected(True, monkeypatch)
        value = episode()
        value.traces[0].info[SUBMISSION_KEY] = {
            "submitted": False,
            "termination_reason": "time_limit",
        }
        box = runtime(b"1")
        asyncio.run(task.score(value.traces[0], box))
        assessment = assess_episode(WireEpisode.model_validate(value.model_dump()))
        assert assessment.reward == 0
        assert assessment.verifier is not None and assessment.verifier.status == "skipped"
        box.run.assert_not_awaited()

    @pytest.mark.parametrize("payload", [b"0.5", b"invalid"])
    def it_strictly_grades_unsubmitted_evaluation_episodes(
        monkeypatch: pytest.MonkeyPatch, payload: bytes
    ) -> None:
        cls = v2_taskset_class()
        task = next(cls(cls.Config(suite="dev:trivial", score_unsubmitted=True)).load())
        monkeypatch.setattr(task, "stage_tests", AsyncMock())
        trace = episode().traces[0]
        trace.info[SUBMISSION_KEY] = {"submitted": False, "termination_reason": "time_limit"}
        box = runtime(payload)
        if payload == b"invalid":
            with pytest.raises(TaskError):
                asyncio.run(task.score(trace, box))
            assert trace.rewards["solved"] is None
            assert trace.info[INFO_KEY]["status"] == "failed"
        else:
            asyncio.run(task.score(trace, box))
            assert trace.reward == 0.5
            assert trace.info[INFO_KEY]["status"] == "completed"
        box.read.assert_awaited_once()

    def it_records_cancellation_and_does_not_swallow_it(monkeypatch: pytest.MonkeyPatch) -> None:
        task = selected(False, monkeypatch)
        trace = episode().traces[0]
        box = runtime(b"1")
        box.run.side_effect = asyncio.CancelledError()
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(task.score(trace, box))
        assert VerifierRecord.model_validate(trace.info[INFO_KEY]).status == "cancelled"

    def it_runs_the_verifier_again_when_the_first_run_leaves_an_empty_reward(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        task = selected(True, monkeypatch)
        trace = episode().traces[0]
        box = scripted([b"", b"1\n"])
        asyncio.run(task.score(trace, box))
        assert trace.rewards["solved"].score == 1
        record = VerifierRecord.model_validate(trace.info[INFO_KEY])
        assert (record.status, record.attempts) == ("completed", 2)
        assert record.retry_diagnostics is not None and "Filesystem" in record.retry_diagnostics
        verifier_runs = [
            c for c in box.run.await_args_list if c.args[0] == ["bash", "/tests/test.sh"]
        ]
        assert len(verifier_runs) == 2

    def it_runs_the_verifier_again_when_the_first_run_leaves_no_reward_file(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        task = selected(True, monkeypatch)
        trace = episode().traces[0]
        box = scripted([b"0"])
        selections = iter([2, 0])

        async def run(argv, env, **kwargs):
            if argv == ["bash", "/tests/test.sh"]:
                return ProgramResult(exit_code=0, stdout="1 failed", stderr="")
            if "df -Pk" in argv[-1]:
                return ProgramResult(exit_code=0, stdout="", stderr="")
            code = next(selections)
            return ProgramResult(exit_code=code, stdout="" if code else "reward.txt", stderr="")

        box.run.side_effect = run
        asyncio.run(task.score(trace, box))
        assert trace.rewards["solved"].score == 0
        assert VerifierRecord.model_validate(trace.info[INFO_KEY]).attempts == 2

    def it_scores_a_present_reward_from_a_single_verifier_run(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        task = selected(True, monkeypatch)
        trace = episode().traces[0]
        asyncio.run(task.score(trace, runtime(b"0")))
        record = VerifierRecord.model_validate(trace.info[INFO_KEY])
        assert (record.attempts, record.retry_diagnostics) == (1, None)

    def it_does_not_rerun_the_verifier_after_malformed_json(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        task = selected(True, monkeypatch)
        trace = episode().traces[0]
        box = runtime(b"{broken", "reward.json")
        with pytest.raises(TaskError):
            asyncio.run(task.score(trace, box))
        assert VerifierRecord.model_validate(trace.info[INFO_KEY]).attempts == 1
