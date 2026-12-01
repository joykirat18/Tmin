"""POSIX publication and process-lifetime writer locking for rollout records."""

import fcntl
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class RecordConflict(ValueError):
    """An immutable record already exists with different contents."""


class CollectionBusy(RuntimeError):
    """Another writer holds this collection."""


def directory(path: Path) -> None:
    if path.absolute() != path.resolve():
        raise ValueError(f"collection paths must not contain symlinks: {path}")
    if not path.exists():
        directory(path.parent)
        path.mkdir(exist_ok=True)
        sync_directory(path.parent)
    if not path.is_dir():
        raise ValueError(f"collection directory is not a directory: {path}")


def read_record(path: Path) -> bytes:
    if path.is_symlink():
        raise ValueError(f"record must not be a symlink: {path}")
    return path.read_bytes()


def check_record(path: Path, payload: bytes) -> bool:
    """Return whether an identical record exists; reject conflicting contents."""
    try:
        existing = read_record(path)
    except FileNotFoundError:
        return False
    if existing != payload:
        raise RecordConflict(f"record already exists with different contents: {path}")
    return True


def sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish(path: Path, payload: bytes) -> None:
    """Publish a complete file under the writer lock; sync contents and directory.

    Temporary files stay beside the destination on the persistent filesystem.
    A killed process may leave a .tmp file, which readers never consider a record.
    """
    if check_record(path, payload):
        # A previous call may have published the name but failed its directory sync.
        sync_directory(path.parent)
        return
    descriptor, name = tempfile.mkstemp(prefix=".publish-", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        # Atomic no-clobber publication, including overlapping saves in one process.
        # Both names refer to actual bytes on this filesystem, never a symlink.
        try:
            os.link(temporary, path)
        except FileExistsError:
            check_record(path, payload)
        sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def writer_lock(root: Path) -> Iterator[None]:
    """Never unlink the lock file: every writer must lock the same inode."""
    directory(root)
    descriptor = os.open(root / ".writer.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise CollectionBusy(f"collection already has a writer: {root}") from error
        yield
    finally:
        os.close(descriptor)
