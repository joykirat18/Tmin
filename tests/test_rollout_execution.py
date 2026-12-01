"""The atomic executor contract, without inference or sandboxes."""

import asyncio
from collections.abc import Awaitable, Callable

import pytest

from terminal_agents_rl.rollout_execution import execute
from terminal_agents_rl.rollouts import Failed, Returned, RolloutRequest, RolloutResult


async def collect(
    requests: list[RolloutRequest[int]], run: Callable[[int], Awaitable[int]]
) -> list[RolloutResult[int]]:
    async with execute(requests, run, concurrency=2) as results:
        return [result async for result in results]


def describe_atomic_execution():
    def it_preserves_distinct_ids_for_identical_inputs_and_isolates_failures() -> None:
        calls: list[int] = []

        async def run(value: int) -> int:
            calls.append(value)
            if value == 0:
                raise ValueError("broken")
            return value

        results = asyncio.run(
            collect(
                [RolloutRequest("a", 1, 1), RolloutRequest("b", 0, 1), RolloutRequest("c", 1, 1)],
                run,
            )
        )
        indexed = {result.request_id: result for result in results}
        assert sorted(calls) == [0, 1, 1]
        assert isinstance(indexed["a"], Returned)
        assert isinstance(indexed["c"], Returned)
        failure = indexed["b"]
        assert isinstance(failure, Failed)
        assert failure.error_type == "ValueError"
        assert "broken" in failure.traceback
        assert not failure.deadline_exceeded

    def it_yields_a_fast_result_before_an_earlier_slow_request() -> None:
        async def scenario() -> None:
            release = asyncio.Event()

            async def run(value: int) -> int:
                if value == 0:
                    await release.wait()
                return value

            requests = [RolloutRequest(str(i), i, 1) for i in range(2)]
            async with execute(requests, run, concurrency=2) as results:
                assert (await anext(results)).request_id == "1"
                release.set()
                assert (await anext(results)).request_id == "0"

        asyncio.run(scenario())

    def it_bounds_admission_and_joins_inflight_work_on_early_exit() -> None:
        async def scenario() -> None:
            started: list[int] = []
            stopped: list[int] = []
            ready = asyncio.Event()

            async def run(value: int) -> int:
                started.append(value)
                if len(started) == 2:
                    ready.set()
                try:
                    await ready.wait()
                    if value == 0:
                        return value
                    await asyncio.Event().wait()
                    return value
                finally:
                    stopped.append(value)

            requests = [RolloutRequest(str(i), i, 1) for i in range(100)]
            async with execute(requests, run, concurrency=2) as results:
                assert (await anext(results)).request_id == "0"
            assert started == [0, 1]
            assert sorted(stopped) == [0, 1]

        asyncio.run(scenario())

    def it_distinguishes_its_deadline_from_a_backend_timeout() -> None:
        async def run(value: int) -> int:
            if value:
                raise TimeoutError("upstream timeout")
            await asyncio.Event().wait()
            return value

        results = asyncio.run(
            collect([RolloutRequest("deadline", 0, 0.01), RolloutRequest("backend", 1, 1)], run)
        )
        failures = {r.request_id: r for r in results if isinstance(r, Failed)}
        assert failures["deadline"].deadline_exceeded
        assert not failures["backend"].deadline_exceeded

    def it_propagates_cancellation_instead_of_recording_a_failure() -> None:
        async def run(value: int) -> int:
            raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            asyncio.run(collect([RolloutRequest("a", 1, 1)], run))

    def it_cancels_inflight_calls_when_the_consumer_is_cancelled() -> None:
        async def scenario() -> None:
            started = asyncio.Event()
            stopped = asyncio.Event()

            async def run(value: int) -> int:
                started.set()
                try:
                    await asyncio.Event().wait()
                    return value
                finally:
                    stopped.set()

            consumer = asyncio.create_task(collect([RolloutRequest("a", 1, 1)], run))
            await started.wait()
            consumer.cancel()
            with pytest.raises(asyncio.CancelledError):
                await consumer
            assert stopped.is_set()

        asyncio.run(scenario())

    def it_rejects_duplicate_ids_before_executing_anything() -> None:
        async def run(value: int) -> int:
            pytest.fail("must not execute an invalid batch")

        with pytest.raises(ValueError, match="unique"):
            asyncio.run(collect([RolloutRequest("a", 1, 1)] * 2, run))

    def it_accepts_an_empty_batch() -> None:
        async def run(value: int) -> int:
            return value

        assert asyncio.run(collect([], run)) == []

    @pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
    def it_requires_a_finite_positive_deadline(timeout: float) -> None:
        with pytest.raises(ValueError, match="finite and positive"):
            RolloutRequest("a", 1, timeout)
