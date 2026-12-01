"""Read-only, writer-excluding snapshots of immutable rollout collections."""

import fcntl
import logging
import os
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from terminal_agents_rl.collection_summary import (
    Assessment,
    Cell,
    Issue,
    Measurement,
    TaskSummary,
    render_summary,
)
from terminal_agents_rl.rollout_files import CollectionBusy, read_record
from terminal_agents_rl.rollout_records import CollectionManifest, RolloutCodec
from terminal_agents_rl.rollout_store import record_path
from terminal_agents_rl.rollouts import Failed, RolloutRequest, RolloutResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CollectionView:
    collection: Path
    manifest: CollectionManifest
    tasks: tuple[TaskSummary, ...]

    def render(self) -> str:
        return render_summary(self.tasks)


@contextmanager
def _snapshot_lock(root: Path) -> Iterator[None]:
    for path in (root, root / "requests", root / "results"):
        if path.absolute() != path.resolve() or not path.is_dir():
            raise ValueError(f"collection directory missing or contains symlinks: {path}")
    # No creation, publication, or write-capable descriptor, even on an empty path.
    descriptor = os.open(root / ".writer.lock", os.O_RDONLY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise CollectionBusy(f"collection has an active writer: {root}") from error
        yield
    finally:
        os.close(descriptor)


def _coordinates[Input](request: RolloutRequest[Input]) -> tuple[str, int]:
    task, repeat = request.metadata.get("task"), request.metadata.get("repeat")
    if not isinstance(task, str) or not task.strip():
        raise ValueError(f"request lacks a task coordinate: {request.id}")
    if type(repeat) is not int or repeat < 0:
        raise ValueError(f"request lacks a nonnegative repeat coordinate: {request.id}")
    return task, repeat


def _cell[Output](
    request_id: str,
    repeat: int,
    result: RolloutResult[Output] | None,
    assess: Callable[[Output], Assessment],
) -> Cell:
    if result is None:
        return Cell(request_id, repeat, None, None)
    Measurement("elapsed", result.elapsed_sec)  # Reject corrupt durations, never hide them.
    if isinstance(result, Failed):
        observation = Assessment(None, (Issue(result.error_type, result.message),))
        return Cell(
            request_id, repeat, observation, result.elapsed_sec, True, result.deadline_exceeded
        )
    return Cell(request_id, repeat, assess(result.value), result.elapsed_sec)


def read_collection[Input, Output](
    collection: Path, *, codec: RolloutCodec[Input, Output], assess: Callable[[Output], Assessment]
) -> CollectionView:
    """Join coordinates and outcomes, retaining compact observations, not trajectories.

    Reads existing files only. An active writer raises CollectionBusy; multiple
    readers can coexist. Corrupt/orphan records and ambiguous coordinates fail
    explicitly. The view includes recorded cells, not unpublished planning intent.
    Supports both screening and older atomic collections carrying task/repeat metadata.
    """
    with _snapshot_lock(collection):
        manifest = CollectionManifest.model_validate_json(read_record(collection / "manifest.json"))
        tasks: dict[str, list[Cell]] = defaultdict(list)
        seen: set[tuple[str, int]] = set()
        result_names = {path.name for path in (collection / "results").glob("*.json")}
        for path in sorted((collection / "requests").glob("*.json")):
            request = codec.requests.validate_json(read_record(path))
            if path != record_path(path.parent, request.id):
                raise ValueError(f"request ID does not match filename: {path}")
            coordinate = _coordinates(request)
            if coordinate in seen:
                raise ValueError(f"duplicate task/repeat coordinate: {coordinate}")
            seen.add(coordinate)
            result = _read_result(collection, request.id, codec, result_names)
            tasks[coordinate[0]].append(_cell(request.id, coordinate[1], result, assess))
        if result_names:
            raise ValueError(f"collection has orphan results: {sorted(result_names)}")
    summaries = tuple(
        TaskSummary(task, tuple(sorted(cells, key=lambda c: c.repeat)))
        for task, cells in sorted(tasks.items())
    )
    logger.info(
        "Collection read collection=%s tasks=%d cells=%d", collection, len(summaries), len(seen)
    )
    return CollectionView(collection, manifest, summaries)


def _read_result[Input, Output](
    root: Path, request_id: str, codec: RolloutCodec[Input, Output], names: set[str]
) -> RolloutResult[Output] | None:
    path = record_path(root / "results", request_id)
    if path.name not in names:
        return None
    result = codec.results.validate_json(read_record(path))
    if result.request_id != request_id:
        raise ValueError(f"result ID does not match filename: {path}")
    names.remove(path.name)
    return result
