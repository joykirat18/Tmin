"""Read the real store through the public view, without a model or writable reader."""

import asyncio
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from terminal_agents_rl.collection_summary import Assessment, Issue, Measurement
from terminal_agents_rl.collection_view import read_collection
from terminal_agents_rl.rollout_files import CollectionBusy
from terminal_agents_rl.rollout_records import CollectionManifest, RolloutCodec
from terminal_agents_rl.rollout_store import open_store, record_path
from terminal_agents_rl.rollouts import Failed, Returned, RolloutRequest, RolloutResult
from terminal_agents_rl.screening import Evaluator, ScreeningTask, screen

CODEC: RolloutCodec[int, Assessment] = RolloutCodec(
    TypeAdapter(RolloutRequest[int]),
    TypeAdapter[RolloutResult[Assessment]](RolloutResult[Assessment]),
)
MANIFEST = CollectionManifest(settings={"example": "synthetic"})


def identity(value: Assessment) -> Assessment:
    return value


def example(root: Path) -> None:
    """Deterministic demonstration data, never presented as real task evidence."""
    with open_store(root, MANIFEST, CODEC) as store:
        for task in ("healthy", "unscorable", "unfinished"):
            store.add_requests(
                [
                    RolloutRequest(f"{task}/{repeat}", 1, 120, {"task": task, "repeat": repeat})
                    for repeat in range(4)
                ]
            )
        for repeat in range(4):
            store.save_result(
                Returned(f"healthy/{repeat}", 10.0 + repeat, Assessment(float(repeat % 2)))
            )
        store.save_result(Failed("unscorable/0", 120, "TimeoutError", "deadline", "stack", True))
        store.save_result(
            Returned("unscorable/1", 20, Assessment(None, (Issue("VerifierError", "no reward"),)))
        )
        store.save_result(Returned("unscorable/2", 10, Assessment(0)))
        store.save_result(
            Returned("unfinished/0", 5, Assessment(1, timings=(Measurement("scoring", 2),)))
        )


def describe_collection_views():
    def it_distinguishes_scored_zero_unscorable_and_pending_cells(tmp_path: Path) -> None:
        example(tmp_path)
        before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        view = read_collection(tmp_path, codec=CODEC, assess=identity)
        tasks = {task.task: task for task in view.tasks}
        healthy, failed, unfinished = tasks["healthy"], tasks["unscorable"], tasks["unfinished"]
        assert healthy.rewards == (0, 1, 0, 1)
        assert (healthy.completed, healthy.scored, healthy.unscorable, healthy.pending) == (
            4,
            4,
            0,
            0,
        )
        assert (failed.completed, failed.scored, failed.unscorable, failed.pending) == (3, 1, 2, 1)
        assert failed.cells[0].deadline_exceeded and failed.cells[0].execution_failed
        assert failed.cells[1].assessment is not None
        assert failed.cells[1].assessment.issues[0].message == "no reward"
        assert unfinished.durations("boot") is None
        scoring = unfinished.durations("scoring")
        assert scoring is not None and scoring.count == 1 and scoring.maximum == 2
        assert view.manifest == MANIFEST
        assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert "| healthy | 4 / 4 | 0 | 4 | 0 | 0 × 2, 1 × 2 | 11.5 / 13.0 | — |" in view.render()

    def it_reads_screen_output_after_resume_and_expansion(tmp_path: Path) -> None:
        async def run(value: int) -> Assessment:
            return Assessment(float(value))

        binding = Evaluator(run, CODEC, {"model": "fake"}, 10)
        for repeats in (2, 2, 3):
            asyncio.run(
                screen(
                    collection=tmp_path,
                    tasks=[ScreeningTask("a", 0)],
                    evaluator=binding,
                    repeats=repeats,
                    concurrency=2,
                )
            )
            view = read_collection(tmp_path, codec=CODEC, assess=identity)
            assert view.tasks[0].requested == repeats
            assert view.tasks[0].scored == repeats

    def it_refuses_an_active_writer_and_releases_its_lock_after_errors(tmp_path: Path) -> None:
        with open_store(tmp_path, MANIFEST, CODEC):
            with pytest.raises(CollectionBusy):
                read_collection(tmp_path, codec=CODEC, assess=identity)
        with open_store(tmp_path, MANIFEST, CODEC) as store:
            store.add_requests([RolloutRequest("missing", 1, 10)])
        with pytest.raises(ValueError, match="coordinate"):
            read_collection(tmp_path, codec=CODEC, assess=identity)
        with open_store(tmp_path, MANIFEST, CODEC):
            pass

    def it_does_not_create_a_missing_collection(tmp_path: Path) -> None:
        root = tmp_path / "absent"
        with pytest.raises(ValueError):
            read_collection(root, codec=CODEC, assess=identity)
        assert not root.exists()

    def it_rejects_duplicate_coordinates_and_orphan_results(tmp_path: Path) -> None:
        with open_store(tmp_path, MANIFEST, CODEC) as store:
            store.add_requests(
                [RolloutRequest(key, 1, 10, {"task": "a", "repeat": 0}) for key in ("a", "b")]
            )
        with pytest.raises(ValueError, match="duplicate"):
            read_collection(tmp_path, codec=CODEC, assess=identity)
        record_path(tmp_path / "requests", "b").unlink()
        record_path(tmp_path / "results", "b").write_bytes(
            CODEC.encode_result(Returned("b", 1, Assessment(0)))
        )
        with pytest.raises(ValueError, match="orphan"):
            read_collection(tmp_path, codec=CODEC, assess=identity)

    def it_rejects_corrupt_results_instead_of_counting_them_as_task_failures(
        tmp_path: Path,
    ) -> None:
        example(tmp_path)
        record_path(tmp_path / "results", "healthy/0").write_text("{broken")
        with pytest.raises(ValueError):
            read_collection(tmp_path, codec=CODEC, assess=identity)

    def it_rejects_symlinked_collection_paths(tmp_path: Path) -> None:
        example(tmp_path / "actual")
        (tmp_path / "link").symlink_to(tmp_path / "actual", target_is_directory=True)
        with pytest.raises(ValueError, match="symlink"):
            read_collection(tmp_path / "link", codec=CODEC, assess=identity)

    def it_renders_an_empty_collection(tmp_path: Path) -> None:
        with open_store(tmp_path, MANIFEST, CODEC):
            pass
        view = read_collection(tmp_path, codec=CODEC, assess=identity)
        assert view.tasks == ()
        assert len(view.render().splitlines()) == 2
