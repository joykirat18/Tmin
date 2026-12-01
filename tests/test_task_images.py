"""How a task whose environment is a Dockerfile names, and gets, its image.

The reference crosses a process boundary -- minted where the taskset loads,
resolved in an env-server worker -- so both halves of the spelling are tested
here rather than at either end.
"""

import asyncio
import os
import tarfile
from io import BytesIO
from pathlib import Path

import pytest

from terminal_agents_rl.task_images import (
    ContextImages,
    ContextRef,
    TaskImageError,
    context_tar,
)


def _task(root: Path, name: str, dockerfile: str = "FROM scratch\n") -> Path:
    task = root / name
    (task / "environment").mkdir(parents=True)
    (task / "environment" / "Dockerfile").write_text(dockerfile)
    return task


def describe_naming_a_task_image():
    def it_names_the_environment_directory_of_a_dockerfile_task(tmp_path):
        task = _task(tmp_path, "with-dockerfile")
        assert ContextRef.for_task(task) == ContextRef(task / "environment")

    def it_names_nothing_for_a_task_that_declares_no_dockerfile(tmp_path):
        (tmp_path / "bare").mkdir()
        assert ContextRef.for_task(tmp_path / "bare") is None

    def it_round_trips_through_the_string_that_crosses_the_wire(tmp_path):
        ref = ContextRef(tmp_path / "environment")
        assert ContextRef.parse(str(ref)) == ref


def describe_telling_a_build_context_from_a_tag_to_pull():
    @pytest.mark.parametrize(
        "image",
        ["ubuntu:22.04", "python:3.11-slim", "localhost:5000/img", "postgres"],
    )
    def it_leaves_a_registry_reference_alone(image):
        """A tag has to survive this untouched -- most runtimes never see a context.

        `localhost:5000/img` is the case that would break a naive split on the
        first colon if the scheme were not checked by name.
        """
        assert ContextRef.parse(image) is None

    def it_refuses_a_reference_that_names_no_directory():
        with pytest.raises(TaskImageError, match="names no build context"):
            ContextRef.parse("broker-context:")


def describe_checking_a_reference_before_building_it():
    def it_says_which_directory_is_missing_rather_than_failing_inside_the_broker(tmp_path):
        """The taskset that minted this ran hours ago, possibly on another tree."""
        with pytest.raises(TaskImageError, match="no Dockerfile in .*gone or has moved"):
            ContextRef(tmp_path / "vanished").check()


def describe_packing_a_build_context():
    def it_packs_the_dockerfile_at_the_root_where_the_builder_looks_for_it(tmp_path):
        task = _task(tmp_path, "task")
        with tarfile.open(fileobj=BytesIO(context_tar(task / "environment"))) as archive:
            assert "Dockerfile" in archive.getnames()

    def it_produces_identical_bytes_for_identical_trees(tmp_path):
        """What lets the broker recognise a context by digesting what it receives.

        The two trees differ in every piece of metadata a filesystem supplies
        and a build ignores: modification times, and the order `rglob` happens
        to walk them in.
        """
        first = _task(tmp_path / "a", "task")
        second = _task(tmp_path / "b", "task")
        for name in ("z.txt", "a.txt"):
            (first / "environment" / name).write_text(name)
        for name in ("a.txt", "z.txt"):
            (second / "environment" / name).write_text(name)
        os.utime(second / "environment" / "Dockerfile", (0, 0))
        assert context_tar(first / "environment") == context_tar(second / "environment")

    def it_produces_different_bytes_when_any_content_changes(tmp_path):
        first = _task(tmp_path / "a", "task")
        second = _task(tmp_path / "b", "task", dockerfile="FROM scratch\nRUN true\n")
        assert context_tar(first / "environment") != context_tar(second / "environment")


def describe_building_a_context_once_per_process():
    def it_builds_a_context_once_however_many_rollouts_ask_for_it(tmp_path, monkeypatch):
        """A rollout group is many episodes of one task, dispatched together."""
        builds = _count_builds(monkeypatch)
        ref = ContextRef.for_task(_task(tmp_path, "task"))
        images = ContextImages()

        tags = asyncio.run(_gather(images.tag_for(ref) for _ in range(16)))

        assert builds == [ref.directory]
        assert len(set(tags)) == 1, "every rollout of a task shares one image"

    def it_builds_each_distinct_context_separately(tmp_path, monkeypatch):
        builds = _count_builds(monkeypatch)
        refs = [ContextRef.for_task(_task(tmp_path, name)) for name in ("one", "two")]
        images = ContextImages()

        asyncio.run(_gather(images.tag_for(ref) for ref in refs))

        assert sorted(builds) == sorted(ref.directory for ref in refs)

    def it_does_not_cache_a_failed_build(tmp_path, monkeypatch):
        """A build that failed on a busy broker has to be retried by the next rollout."""
        attempts = []

        def flaky(directory, timeout):
            attempts.append(directory)
            if len(attempts) == 1:
                raise RuntimeError("broker busy")
            return "built:task"

        monkeypatch.setattr("terminal_agents_rl.task_images.build_context", flaky)
        ref = ContextRef.for_task(_task(tmp_path, "task"))
        images = ContextImages()

        with pytest.raises(RuntimeError, match="broker busy"):
            asyncio.run(images.tag_for(ref))
        assert asyncio.run(images.tag_for(ref)) == "built:task"
        assert len(attempts) == 2


def _count_builds(monkeypatch) -> list[Path]:
    """Record every build the broker would have been asked for.

    Each build answers with a tag of its own, as the broker does today: it mints
    a fresh identifier per call rather than deriving one from the context.
    """
    calls: list[Path] = []

    def build(directory: Path, timeout: float) -> str:
        calls.append(directory)
        return f"built:{directory.parent.name}:{len(calls)}"

    monkeypatch.setattr("terminal_agents_rl.task_images.build_context", build)
    return calls


async def _gather(coroutines):
    return await asyncio.gather(*coroutines)


def describe_forgetting_an_image_that_no_longer_exists():
    def it_rebuilds_on_the_next_request(tmp_path, monkeypatch):
        builds = _count_builds(monkeypatch)
        ref = ContextRef.for_task(_task(tmp_path, "task"))
        images = ContextImages()

        first = asyncio.run(images.tag_for(ref))
        images.forget(ref, first)
        asyncio.run(images.tag_for(ref))

        assert builds == [ref.directory, ref.directory]

    def it_keeps_a_tag_that_another_rollout_has_already_rebuilt(tmp_path, monkeypatch):
        """A group's rollouts fail together, and all of them try to recover.

        The first rebuilds; the rest must not then discard the fresh tag and
        set off a rebuild apiece.
        """
        builds = _count_builds(monkeypatch)
        ref = ContextRef.for_task(_task(tmp_path, "task"))
        images = ContextImages()

        stale = asyncio.run(images.tag_for(ref))
        images.forget(ref, stale)
        rebuilt = asyncio.run(images.tag_for(ref))

        for _ in range(15):  # the rest of the group, still holding the stale tag
            images.forget(ref, stale)

        assert asyncio.run(images.tag_for(ref)) == rebuilt
        assert len(builds) == 2
