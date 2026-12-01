"""The public screening call owns grid identity, resume, and bounded execution."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from terminal_agents_rl.rollout_files import CollectionBusy, RecordConflict
from terminal_agents_rl.rollout_records import RolloutCodec
from terminal_agents_rl.rollout_store import open_store
from terminal_agents_rl.rollouts import Failed, RolloutRequest, RolloutResult
from terminal_agents_rl.screening import Evaluator, ScreeningRun, ScreeningTask, screen
from terminal_agents_rl.screening_plan import plan_requests

CODEC: RolloutCodec[int, int] = RolloutCodec(
    TypeAdapter(RolloutRequest[int]), TypeAdapter[RolloutResult[int]](RolloutResult[int])
)
TASKS = (ScreeningTask("suite:a", 1), ScreeningTask("suite:b", 2))


def evaluator(run: Callable[[int], Awaitable[int]]) -> Evaluator[int, int]:
    return Evaluator(run, CODEC, {"model": "test-v1", "harness": "fake-v1"}, 10.0)


def saved_files(root: Path) -> dict[str, bytes]:
    return {str(path.relative_to(root)): path.read_bytes() for path in root.glob("*/*.json")}


def describe_screening_coordinates():
    def it_keeps_existing_ids_when_tasks_are_reordered_and_repeats_grow() -> None:
        initial = plan_requests(TASKS, repeats=4, timeout_sec=10)
        expanded = plan_requests(TASKS[::-1], repeats=6, timeout_sec=10)
        assert {r.id: r for r in initial}.items() <= {r.id: r for r in expanded}.items()
        assert {r.metadata["repeat"] for r in initial} == {0, 1, 2, 3}

    def it_keeps_delimiters_unicode_and_path_like_ids_unambiguous() -> None:
        tasks = [ScreeningTask(key, 1) for key in ("a/1", "a", '["a",1]', "../任务")]
        requests = plan_requests(tasks, repeats=12, timeout_sec=10)
        assert len({r.id for r in requests}) == 48
        assert {r.metadata["task"] for r in requests} == {task.id for task in tasks}

    @pytest.mark.parametrize("key", ["", " \n"])
    def it_rejects_blank_task_ids(key: str) -> None:
        with pytest.raises(ValueError, match="task ID"):
            ScreeningTask(key, 1)


def describe_filling_a_screening_collection():
    def it_resumes_without_reexecution_then_adds_only_the_missing_columns(tmp_path: Path) -> None:
        calls: list[int] = []

        async def run(value: int) -> int:
            calls.append(value)
            return value

        async def scenario() -> None:
            binding = evaluator(run)
            first = await screen(
                collection=tmp_path, tasks=TASKS, evaluator=binding, repeats=4, concurrency=2
            )
            assert first == ScreeningRun(tmp_path, 8, 8)
            original = saved_files(tmp_path)
            resumed = await screen(
                collection=tmp_path, tasks=TASKS[::-1], evaluator=binding, repeats=4, concurrency=1
            )
            assert resumed == ScreeningRun(tmp_path, 8, 0)
            extended = await screen(
                collection=tmp_path, tasks=TASKS, evaluator=binding, repeats=6, concurrency=3
            )
            assert extended == ScreeningRun(tmp_path, 12, 4)
            assert original.items() <= saved_files(tmp_path).items()
            assert sorted(calls) == [1] * 6 + [2] * 6
            with open_store(tmp_path, binding.manifest(), CODEC) as store:
                assert store.pending_requests() == []
                assert len(list(store.iter_results())) == 12

        asyncio.run(scenario())

    def it_adds_rows_without_deleting_omitted_tasks_or_extra_repeats(tmp_path: Path) -> None:
        async def run(value: int) -> int:
            return value

        async def scenario() -> None:
            binding = evaluator(run)
            await screen(
                collection=tmp_path, tasks=TASKS[:1], evaluator=binding, repeats=4, concurrency=1
            )
            original = saved_files(tmp_path)
            receipt = await screen(
                collection=tmp_path, tasks=TASKS[1:], evaluator=binding, repeats=2, concurrency=1
            )
            assert receipt == ScreeningRun(tmp_path, 6, 2)
            receipt = await screen(
                collection=tmp_path, tasks=TASKS, evaluator=binding, repeats=1, concurrency=1
            )
            assert receipt == ScreeningRun(tmp_path, 6, 0)
            assert original.items() <= saved_files(tmp_path).items()

        asyncio.run(scenario())

    def it_cancels_cleanly_and_resumes_even_when_the_next_call_omits_the_tasks(
        tmp_path: Path,
    ) -> None:
        async def scenario() -> None:
            blocked = asyncio.Event()
            calls = 0

            async def interrupted(value: int) -> int:
                nonlocal calls
                calls += 1
                if calls == 2:
                    blocked.set()
                    await asyncio.Event().wait()
                return value

            binding = evaluator(interrupted)
            worker = asyncio.create_task(
                screen(
                    collection=tmp_path, tasks=TASKS, evaluator=binding, repeats=2, concurrency=1
                )
            )
            try:
                await asyncio.wait_for(blocked.wait(), timeout=5)
            finally:
                worker.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await worker
            original = saved_files(tmp_path)
            assert len(list((tmp_path / "results").glob("*.json"))) == 1
            receipt = await screen(
                collection=tmp_path, tasks=[], evaluator=binding, repeats=1, concurrency=2
            )
            assert receipt == ScreeningRun(tmp_path, 4, 3)
            assert calls == 5  # The cancelled cell executes again.
            assert original.items() <= saved_files(tmp_path).items()

        asyncio.run(scenario())

    def it_keeps_failures_terminal_and_continues_other_cells(tmp_path: Path) -> None:
        async def run(value: int) -> int:
            if value == 1:
                raise RuntimeError("unusable task")
            return value

        async def scenario() -> None:
            binding = evaluator(run)
            await screen(
                collection=tmp_path, tasks=TASKS, evaluator=binding, repeats=2, concurrency=2
            )
            receipt = await screen(
                collection=tmp_path, tasks=TASKS, evaluator=binding, repeats=2, concurrency=1
            )
            assert receipt.executed_now == 0
            with open_store(tmp_path, binding.manifest(), CODEC) as store:
                results = list(store.iter_results())
            assert len(results) == 4
            assert sum(isinstance(result, Failed) for result in results) == 2

        asyncio.run(scenario())

    def it_enforces_the_evaluator_deadline(tmp_path: Path) -> None:
        async def run(value: int) -> int:
            await asyncio.Event().wait()
            return value

        binding = replace(evaluator(run), timeout_sec=0.01)
        asyncio.run(
            screen(
                collection=tmp_path, tasks=TASKS[:1], evaluator=binding, repeats=1, concurrency=1
            )
        )
        with open_store(tmp_path, binding.manifest(), CODEC) as store:
            result = next(store.iter_results())
        assert isinstance(result, Failed)
        assert result.deadline_exceeded

    def it_limits_active_calls_to_the_requested_concurrency(tmp_path: Path) -> None:
        async def scenario() -> None:
            full = asyncio.Event()
            active = peak = 0

            async def run(value: int) -> int:
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                if active == 3:
                    full.set()
                await full.wait()
                active -= 1
                return value

            await asyncio.wait_for(
                screen(
                    collection=tmp_path,
                    tasks=TASKS,
                    evaluator=evaluator(run),
                    repeats=4,
                    concurrency=3,
                ),
                timeout=5,
            )
            assert peak == 3
            assert active == 0

        asyncio.run(scenario())


def describe_rejecting_incompatible_screening_calls():
    @pytest.mark.parametrize("field", ["model", "harness", "timeout"])
    def it_rejects_changed_evaluation_settings_before_adding_new_tasks(
        tmp_path: Path, field: str
    ) -> None:
        async def run(value: int) -> int:
            return value

        async def scenario() -> None:
            binding = evaluator(run)
            await screen(
                collection=tmp_path, tasks=TASKS[:1], evaluator=binding, repeats=1, concurrency=1
            )
            original = saved_files(tmp_path)
            changed = replace(binding, settings={**binding.settings, field: "changed"})
            if field == "timeout":
                changed = replace(binding, timeout_sec=20)
            with pytest.raises(RecordConflict):
                await screen(
                    collection=tmp_path,
                    tasks=TASKS[1:],
                    evaluator=changed,
                    repeats=1,
                    concurrency=1,
                )
            assert saved_files(tmp_path) == original

        asyncio.run(scenario())

    def it_rejects_changed_task_inputs_before_publishing_any_new_cells(tmp_path: Path) -> None:
        async def run(value: int) -> int:
            return value

        async def scenario() -> None:
            binding = evaluator(run)
            await screen(
                collection=tmp_path, tasks=TASKS[:1], evaluator=binding, repeats=1, concurrency=1
            )
            original = saved_files(tmp_path)
            with pytest.raises(RecordConflict):
                await screen(
                    collection=tmp_path,
                    tasks=[TASKS[1], ScreeningTask(TASKS[0].id, 99)],
                    evaluator=binding,
                    repeats=2,
                    concurrency=1,
                )
            assert saved_files(tmp_path) == original

        asyncio.run(scenario())

    @pytest.mark.parametrize("value", [0, -1, True, 1.5])
    @pytest.mark.parametrize("field", ["repeats", "concurrency"])
    def it_rejects_invalid_counts_before_creating_a_collection(
        tmp_path: Path, field: str, value: int
    ) -> None:
        async def run(value: int) -> int:
            raise AssertionError("must not execute")

        root = tmp_path / "collection"
        with pytest.raises(ValueError, match=field):
            asyncio.run(
                screen(
                    collection=root,
                    tasks=TASKS,
                    evaluator=evaluator(run),
                    repeats=value if field == "repeats" else 1,
                    concurrency=value if field == "concurrency" else 1,
                )
            )
        assert not root.exists()

    def it_rejects_duplicate_task_ids_before_creating_a_collection(tmp_path: Path) -> None:
        async def run(value: int) -> int:
            return value

        root = tmp_path / "collection"
        with pytest.raises(ValueError, match="unique"):
            asyncio.run(
                screen(
                    collection=root,
                    tasks=[TASKS[0], TASKS[0]],
                    evaluator=evaluator(run),
                    repeats=1,
                    concurrency=1,
                )
            )
        assert not root.exists()

    def it_rejects_a_second_screening_writer(tmp_path: Path) -> None:
        async def scenario() -> None:
            started = asyncio.Event()

            async def run(value: int) -> int:
                started.set()
                await asyncio.Event().wait()
                return value

            binding = evaluator(run)
            worker = asyncio.create_task(
                screen(
                    collection=tmp_path, tasks=TASKS, evaluator=binding, repeats=1, concurrency=1
                )
            )
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                with pytest.raises(CollectionBusy):
                    await screen(
                        collection=tmp_path,
                        tasks=TASKS,
                        evaluator=binding,
                        repeats=2,
                        concurrency=1,
                    )
            finally:
                worker.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await worker

        asyncio.run(scenario())
