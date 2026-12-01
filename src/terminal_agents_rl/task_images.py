"""Images for tasks whose environment is a Dockerfile rather than a pullable tag.

verifiers hands a runtime exactly one field naming the box a task wants --
``TaskData.image`` -- and every runtime reads it in its own backend's terms. The
Docker runtime treats it as a daemon reference, Modal's passes it to
``Image.from_registry``, and Prime's treats it as a platform reference the
platform *auto-builds on first use* and caches. This module defines what that
field means for the broker: either a tag to pull, or a directory the broker
builds when a rollout first needs it.

That distinction is a type here rather than a string convention, because it
crosses a process boundary. The taskset mints a reference in the orchestrator;
an env-server worker resolves it hours later. One class owns the spelling, the
parsing, and the failure message, so neither side is reading a prefix off a
string and hoping.

Resolving at first use rather than at load is the point. An image is only needed
when a rollout provisions a sandbox from it, so building at load costs one image
per task *in the corpus* rather than per task the run *samples* -- 14,601 of them
for the full TMax corpus, ahead of the first rollout, on a disk that does not
hold them.
"""

from __future__ import annotations

import asyncio
import io
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

#: A first build of an "intricate" TMax base carries a torch stack.
DEFAULT_BUILD_TIMEOUT_SEC = 3600.0


class TaskImageError(RuntimeError):
    """A task's image could not be resolved."""


@dataclass(frozen=True)
class ContextRef:
    """An image the broker builds from a directory, rather than one it pulls.

    Spelled ``broker-context:/path/to/task/environment``. The scheme is what
    distinguishes it from a registry reference; ``ubuntu:22.04`` and
    ``localhost:5000/img`` both parse as tags, because their leading segment is
    not this scheme.
    """

    directory: Path

    #: Leading segment marking an image reference as one of ours.
    SCHEME: ClassVar[str] = "broker-context"

    def __str__(self) -> str:
        return f"{self.SCHEME}:{self.directory}"

    @classmethod
    def parse(cls, image: str) -> ContextRef | None:
        """*image* as a context reference, or ``None`` when it names a tag to pull."""
        scheme, separator, directory = image.partition(":")
        if not separator or scheme != cls.SCHEME:
            return None
        if not directory:
            raise TaskImageError(f"image reference {image!r} names no build context directory")
        return cls(Path(directory))

    @classmethod
    def for_task(cls, task_dir: Path) -> ContextRef | None:
        """A reference to *task_dir*'s image, or ``None`` when it declares no Dockerfile."""
        environment = task_dir / "environment"
        return cls(environment) if (environment / "Dockerfile").is_file() else None

    def check(self) -> None:
        """Raise unless this reference still names a build context.

        The reference is minted in one process and resolved in another, so the
        tree can have moved in between. Saying which directory is missing beats
        the broker's report that a tar it was handed would not open.
        """
        if not (self.directory / "Dockerfile").is_file():
            raise TaskImageError(
                f"no Dockerfile in {self.directory} -- the task tree this reference "
                "was minted from is gone or has moved"
            )


class ContextImages:
    """Broker-built images, one build per context per process.

    A rollout group is several episodes of a single task, dispatched together,
    so without a gate the group's first moment would build one context as many
    times over as it has episodes. The gate is per context: two different tasks
    still build concurrently.

    The cache is per process, and an env server is a pool of worker processes,
    so a context can still be built once per worker. Docker's layer cache makes
    every build after the first cheap; :mod:`docker_sandbox_broker` collapses
    them entirely once its builds are content-addressed.
    """

    def __init__(self) -> None:
        self._tags: dict[Path, str] = {}
        self._gates: dict[Path, asyncio.Lock] = {}

    async def tag_for(self, ref: ContextRef, timeout: float = DEFAULT_BUILD_TIMEOUT_SEC) -> str:
        """The tag for *ref*'s image, building it if this process has not already."""
        async with self._gates.setdefault(ref.directory, asyncio.Lock()):
            if (tag := self._tags.get(ref.directory)) is None:
                ref.check()
                tag = await asyncio.to_thread(build_context, ref.directory, timeout)
                self._tags[ref.directory] = tag
            return tag

    def forget(self, ref: ContextRef, tag: str) -> None:
        """Drop *tag*, so the next caller rebuilds, if it is still what is held.

        Compares before dropping because a group's rollouts fail together: the
        first to notice a collected image rebuilds it, and the rest must not
        then discard the tag it just produced.
        """
        if self._tags.get(ref.directory) == tag:
            del self._tags[ref.directory]


def build_context(directory: Path, timeout: float = DEFAULT_BUILD_TIMEOUT_SEC) -> str:
    """Build *directory* through the broker and return the image tag."""
    from terminal_agents_rl.broker import sandbox_client

    with sandbox_client() as client:
        return client.build_image(context_tar(directory), timeout=timeout)


def context_tar(directory: Path) -> bytes:
    """*directory* as an uncompressed tar, which is what the broker's build takes.

    Byte-for-byte identical for identical trees: entries are sorted and the
    metadata a filesystem supplies but a build ignores -- timestamps, owners,
    permission bits beyond the executable one -- is zeroed. That is what lets
    the broker recognise a context it has already built by digesting what it
    receives, rather than trusting a name.

    In memory rather than on disk: a task's build context is a Dockerfile and a
    few fixtures -- 5 KB on average across the TMax corpus -- and a temporary
    file per task would need cleaning up on every failure path.
    """
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for path in sorted(directory.rglob("*")):
            archive.add(
                path,
                arcname=path.relative_to(directory).as_posix(),
                recursive=False,
                filter=_without_host_metadata,
            )
    return buffer.getvalue()


def _without_host_metadata(entry: tarfile.TarInfo) -> tarfile.TarInfo:
    """*entry* stripped of everything the build does not read."""
    entry.mtime = 0
    entry.uid = entry.gid = 0
    entry.uname = entry.gname = ""
    entry.mode = 0o755 if entry.isdir() or entry.mode & 0o111 else 0o644
    return entry
