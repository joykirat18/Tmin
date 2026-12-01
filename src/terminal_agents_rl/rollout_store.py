"""Immutable request/result files. Missing results are the only resume cursor."""

import hashlib
import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from terminal_agents_rl.rollout_files import (
    check_record,
    directory,
    publish,
    read_record,
    sync_directory,
    writer_lock,
)
from terminal_agents_rl.rollout_records import CollectionManifest, RolloutCodec, canonical_json
from terminal_agents_rl.rollouts import RolloutRequest, RolloutResult

logger = logging.getLogger(__name__)


def record_path(root: Path, request_id: str) -> Path:
    """IDs are opaque identifiers, never filesystem paths."""
    return root / f"{hashlib.sha256(request_id.encode()).hexdigest()}.json"


class RolloutStore[Input, Output]:
    """Use through ``open_store``; methods reject use after the writer lock is released."""

    def __init__(self, root: Path, codec: RolloutCodec[Input, Output]) -> None:
        self.root = root
        self.codec = codec
        self.closed = False

    def _check_open(self) -> None:
        if self.closed:
            raise RuntimeError("rollout store is closed")

    def add_requests(self, requests: Sequence[RolloutRequest[Input]]) -> None:
        self._check_open()
        encoded: dict[Path, bytes] = {}
        for request in requests:
            path = record_path(self.root / "requests", request.id)
            payload = self.codec.encode_request(request)
            if path in encoded and encoded[path] != payload:
                raise ValueError(f"conflicting requests in batch: {request.id}")
            check_record(path, payload)
            encoded[path] = payload
        for path, payload in encoded.items():
            publish(path, payload)
        logger.info("Rollout requests recorded count=%d collection=%s", len(encoded), self.root)

    def iter_requests(self) -> Iterator[RolloutRequest[Input]]:
        self._check_open()
        for path in sorted((self.root / "requests").glob("*.json")):
            self._check_open()
            request = self.codec.requests.validate_json(read_record(path))
            if path != record_path(path.parent, request.id):
                raise ValueError(f"request ID does not match filename: {path}")
            yield request

    def iter_results(self) -> Iterator[RolloutResult[Output]]:
        self._check_open()
        for path in sorted((self.root / "results").glob("*.json")):
            self._check_open()
            result = self.codec.results.validate_json(read_record(path))
            if path != record_path(path.parent, result.request_id):
                raise ValueError(f"result ID does not match filename: {path}")
            self._require_request(result.request_id)
            yield result

    def pending_requests(self) -> list[RolloutRequest[Input]]:
        self._check_open()
        # Published filenames are completion receipts. Do not reread all trajectory
        # payloads just to resume a large collection; iter_results validates them.
        completed = set()
        for path in (self.root / "results").glob("*.json"):
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"result must be a regular file: {path}")
            if not (self.root / "requests" / path.name).is_file():
                raise ValueError(f"result has no request: {path}")
            completed.add(path.name)
        return [
            request
            for request in self.iter_requests()
            if record_path(self.root / "results", request.id).name not in completed
        ]

    def _require_request(self, request_id: str) -> None:
        path = record_path(self.root / "requests", request_id)
        request = self.codec.requests.validate_json(read_record(path))
        if request.id != request_id:
            raise ValueError(f"request ID does not match filename: {path}")

    def save_result(self, result: RolloutResult[Output]) -> None:
        self._check_open()
        self._require_request(result.request_id)
        publish(
            record_path(self.root / "results", result.request_id), self.codec.encode_result(result)
        )
        logger.debug("Rollout result saved id=%s collection=%s", result.request_id, self.root)


@contextmanager
def open_store[Input, Output](
    root: Path, manifest: CollectionManifest, codec: RolloutCodec[Input, Output]
) -> Iterator[RolloutStore[Input, Output]]:
    """Create or reopen a collection, rejecting changed behavioral settings.

    The caller must place actual run collections on the verified shared workspace.
    Opening owns the writer lock until exit, including across async execution.
    """
    with writer_lock(root):
        if not (root / "manifest.json").exists() and any(root.glob("*/*.json")):
            raise ValueError("collection has records but no manifest")
        publish(root / "manifest.json", canonical_json(manifest.model_dump_json().encode()))
        for name in ("requests", "results"):
            directory(root / name)
        sync_directory(root)
        sync_directory(root.parent)
        store = RolloutStore(root, codec)
        try:
            yield store
        finally:
            store.closed = True
