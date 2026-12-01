"""At-least-once collection recovery, immutable records, and writer exclusion."""

import asyncio
import multiprocessing
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Never

import pytest
from pydantic import TypeAdapter

from terminal_agents_rl import rollout_files
from terminal_agents_rl.persistent_rollouts import run_pending
from terminal_agents_rl.rollout_files import CollectionBusy, RecordConflict
from terminal_agents_rl.rollout_records import CollectionManifest, RolloutCodec
from terminal_agents_rl.rollout_store import RolloutStore, open_store, record_path
from terminal_agents_rl.rollouts import Failed, Returned, RolloutRequest, RolloutResult

MANIFEST = CollectionManifest(settings={"model": "test", "harness": "fake-v1"})
CODEC: RolloutCodec[int, int] = RolloutCodec(
    TypeAdapter(RolloutRequest[int]), TypeAdapter[RolloutResult[int]](RolloutResult[int])
)


def request(key: str, value: int = 1) -> RolloutRequest[int]:
    return RolloutRequest(key, value, 10, metadata={"task": "a", "repeat": value})


def crash_writer(root: str, ready: Connection) -> Never:
    """Crash after a committed result, leaving the lock inode behind."""
    with open_store(Path(root), MANIFEST, CODEC) as store:
        store.add_requests([request("a"), request("b")])
        store.save_result(Returned("a", 0.1, 1))
        ready.send(True)
        ready.recv()
        os._exit(0)


def describe_immutable_collection_records():
    def it_never_overwrites_a_result_when_saves_overlap(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        barrier = threading.Barrier(2)
        original = rollout_files.os.link

        def simultaneous_link(source: Path, destination: Path) -> None:
            barrier.wait(timeout=10)
            original(source, destination)

        with open_store(tmp_path, MANIFEST, CODEC) as store:
            store.add_requests([request("a")])
            monkeypatch.setattr(rollout_files.os, "link", simultaneous_link)
            with ThreadPoolExecutor(max_workers=2) as pool:
                saves = [pool.submit(store.save_result, Returned("a", 0.1, n)) for n in (1, 2)]
                errors = [save.exception(timeout=10) for save in saves]
            assert sum(isinstance(error, RecordConflict) for error in errors) == 1
            assert sum(error is None for error in errors) == 1
            assert len(list(store.iter_results())) == 1

    def it_rejects_corrupt_published_results_on_read(tmp_path: Path) -> None:
        with open_store(tmp_path, MANIFEST, CODEC) as store:
            store.add_requests([request("a")])
            store.save_result(Returned("a", 0.1, 1))
            record_path(tmp_path / "results", "a").write_text('{"broken":')
            with pytest.raises(ValueError):
                list(store.iter_results())

    def it_round_trips_requests_results_and_coordinates(tmp_path: Path) -> None:
        failed = Failed("b", 0.1, "TaskError", "broken", "stack", False)
        with open_store(tmp_path, MANIFEST, CODEC) as store:
            store.add_requests([request("a"), request("b")])
            store.save_result(Returned("a", 0.2, 7))
            store.save_result(failed)
        with open_store(tmp_path, MANIFEST, CODEC) as store:
            assert store.pending_requests() == []
            results = {r.request_id: r for r in store.iter_results()}
            assert results == {"a": Returned("a", 0.2, 7), "b": failed}
            assert {r.id: r.metadata for r in store.iter_requests()}["a"]["repeat"] == 1

    def it_rejects_changed_inputs_settings_and_results(tmp_path: Path) -> None:
        with open_store(tmp_path, MANIFEST, CODEC) as store:
            store.add_requests([request("a")])
            store.add_requests([request("a")])
            with pytest.raises(RecordConflict):
                store.add_requests([request("a", 2)])
            store.save_result(Returned("a", 0.1, 1))
            store.save_result(Returned("a", 0.1, 1))
            with pytest.raises(RecordConflict):
                store.save_result(Returned("a", 0.2, 2))
            with pytest.raises(FileNotFoundError):
                store.save_result(Returned("unknown", 0.1, 1))
        with (
            pytest.raises(RecordConflict),
            open_store(tmp_path, CollectionManifest(settings={"model": "different"}), CODEC),
        ):
            pass

    def it_treats_ids_as_data_not_paths(tmp_path: Path) -> None:
        key = "../../outside/任务"
        with open_store(tmp_path, MANIFEST, CODEC) as store:
            store.add_requests([request(key)])
            assert store.pending_requests()[0].id == key
        assert record_path(tmp_path / "requests", key).is_file()

    def it_rejects_conflicting_batches_before_publishing_new_requests(tmp_path: Path) -> None:
        with open_store(tmp_path, MANIFEST, CODEC) as store:
            with pytest.raises(ValueError, match="conflicting"):
                store.add_requests([request("a"), request("a", 2)])
            assert list(store.iter_requests()) == []

    def it_rejects_use_after_the_writer_lock_is_released(tmp_path: Path) -> None:
        with open_store(tmp_path, MANIFEST, CODEC) as store:
            pass
        with pytest.raises(RuntimeError, match="closed"):
            store.add_requests([request("a")])

    def it_refuses_to_relabel_a_collection_whose_manifest_is_missing(tmp_path: Path) -> None:
        with open_store(tmp_path, MANIFEST, CODEC) as store:
            store.add_requests([request("a")])
        (tmp_path / "manifest.json").unlink()
        with pytest.raises(ValueError, match="no manifest"), open_store(tmp_path, MANIFEST, CODEC):
            pass


def describe_recovering_execution():
    def it_does_not_retry_a_saved_execution_failure(tmp_path: Path) -> None:
        calls = 0

        async def run(value: int) -> int:
            nonlocal calls
            calls += 1
            raise RuntimeError("unusable task")

        async def scenario() -> None:
            for _ in range(2):
                with open_store(tmp_path, MANIFEST, CODEC) as store:
                    store.add_requests([request("a")])
                    async with run_pending(store, run, concurrency=1) as results:
                        async for _ in results:
                            pass
                    assert isinstance(next(store.iter_results()), Failed)
            assert calls == 1

        asyncio.run(scenario())

    def it_finishes_publication_before_releasing_a_cancelled_writers_lock(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started = threading.Event()
        release = threading.Event()
        original = RolloutStore.save_result

        def delayed(store: RolloutStore[int, int], result: RolloutResult[int]) -> None:
            started.set()
            assert release.wait(10)
            original(store, result)

        monkeypatch.setattr(RolloutStore, "save_result", delayed)

        async def run(value: int) -> int:
            return value

        async def scenario() -> None:
            async def consume() -> None:
                with open_store(tmp_path, MANIFEST, CODEC) as store:
                    store.add_requests([request("a")])
                    async with run_pending(store, run, concurrency=1) as results:
                        async for _ in results:
                            pass

            consumer = asyncio.create_task(consume())
            try:
                assert await asyncio.to_thread(started.wait, 10)
                consumer.cancel()
                await asyncio.sleep(0)
                consumer.cancel()
                await asyncio.sleep(0)
                with pytest.raises(CollectionBusy), open_store(tmp_path, MANIFEST, CODEC):
                    pass
            finally:
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await consumer
            with open_store(tmp_path, MANIFEST, CODEC) as store:
                assert store.pending_requests() == []

        asyncio.run(scenario())

    def it_resumes_missing_ids_and_appends_repeats_without_replacing_results(
        tmp_path: Path,
    ) -> None:
        calls: list[int] = []

        async def run(value: int) -> int:
            calls.append(value)
            return value

        async def scenario() -> None:
            with open_store(tmp_path, MANIFEST, CODEC) as store:
                store.add_requests([request("a", 1), request("b", 2)])
                async with run_pending(store, run, concurrency=1) as results:
                    first = await anext(results)
                    assert len(list(store.iter_results())) == 1
                    saved_path = record_path(tmp_path / "results", first.request_id)
                    saved = saved_path.read_bytes()
            with open_store(tmp_path, MANIFEST, CODEC) as store:
                store.add_requests([request("c", 3)])
                async with run_pending(store, run, concurrency=2) as results:
                    assert len([r async for r in results]) == 2
                assert store.pending_requests() == []
                assert len(list(store.iter_results())) == 3
            assert saved_path.read_bytes() == saved
            assert sorted(calls) == [1, 2, 3]

        asyncio.run(scenario())

    def it_reexecutes_a_completed_call_if_its_result_was_not_saved(tmp_path: Path) -> None:
        calls: list[int] = []

        async def run(value: int) -> int:
            calls.append(value)
            return value

        with open_store(tmp_path, MANIFEST, CODEC) as store:
            store.add_requests([request("a")])
            asyncio.run(run(1))  # Execution succeeded, but the process lost the result.

        async def resume() -> None:
            with open_store(tmp_path, MANIFEST, CODEC) as store:
                async with run_pending(store, run, concurrency=1) as results:
                    assert len([r async for r in results]) == 1

        asyncio.run(resume())
        assert calls == [1, 1]

    def it_ignores_unpublished_partial_files(tmp_path: Path) -> None:
        with open_store(tmp_path, MANIFEST, CODEC) as store:
            store.add_requests([request("a")])
            (tmp_path / "results" / ".publish-torn.tmp").write_text('{"request_id":')
            assert [r.id for r in store.pending_requests()] == ["a"]

    def it_leaves_work_pending_when_publication_fails(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail_link(source: Path, destination: Path) -> Never:
            raise OSError("simulated publication failure")

        with open_store(tmp_path, MANIFEST, CODEC) as store:
            store.add_requests([request("a")])
            monkeypatch.setattr(rollout_files.os, "link", fail_link)
            with pytest.raises(OSError, match="publication"):
                store.save_result(Returned("a", 0.1, 1))
            assert [r.id for r in store.pending_requests()] == ["a"]

    def it_excludes_a_second_process_and_recovers_the_lock_after_a_crash(tmp_path: Path) -> None:
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(target=crash_writer, args=(str(tmp_path), child))
        process.start()
        child.close()
        try:
            assert parent.poll(10), "child did not acquire the writer lock"
            assert parent.recv()
            with pytest.raises(CollectionBusy), open_store(tmp_path, MANIFEST, CODEC):
                pass
            parent.send(True)
            process.join(10)
            assert process.exitcode == 0
            with open_store(tmp_path, MANIFEST, CODEC) as store:
                assert [r.id for r in store.pending_requests()] == ["b"]
        finally:
            if process.is_alive():
                process.terminate()
            process.join(10)
            parent.close()
