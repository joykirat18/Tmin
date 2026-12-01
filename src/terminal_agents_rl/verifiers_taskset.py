"""Harbor tasks that carry a Dockerfile rather than an image, for verifiers.

verifiers reads ``[environment].docker_image`` from a task and provisions from
that tag. A task whose environment is a Dockerfile it refuses outright, because
running one on the harness's default image would score the policy in an
environment the task never asked for -- a fair refusal, and the wrong answer for
us, because every task we train on is a Dockerfile. TMax's corpus is generated
that way and so is TerminalBench's.

The missing step is a build, and the broker already does builds. So this is the
taskset that fills it in: take verifiers' own parse, and where it hands back "no
image, this task has a Dockerfile", name the directory holding that Dockerfile
as the task's image.

Naming rather than building is deliberate. An image is needed when a rollout
provisions a sandbox, not when a taskset is read, and a taskset is read whole
before the first rollout -- so building here cost one image per task in the
corpus rather than per task the run sampled. On the 256-task slice that was a
multi-minute silent prelude to every run; on the full 14,601-task corpus it is
not something the disk can hold. What a task carries away from here is a
:class:`~terminal_agents_rl.task_images.ContextRef`, which
:mod:`terminal_agents_rl.verifiers_runtime` resolves into a real tag the first
time a rollout needs one.
"""

from __future__ import annotations

import random
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from terminal_agents_rl.task_images import ContextRef


def config_class():
    """The taskset's configuration.

    Built on demand rather than at import, because verifiers lives in prime-rl's
    environment and this package has to import everywhere.
    """
    from verifiers.v1.tasksets.harbor import HarborConfig

    class BrokerHarborConfig(HarborConfig):
        type: Literal["local-broker-harbor"] = "local-broker-harbor"

        suite: str | None = None
        """A suite from :mod:`terminal_agents_rl.suites`, by name.

        The way to name tasks in a run config. Our corpora are produced locally
        -- TMax is translated from its generator's format, then filtered into
        suites -- so there is no registry to download them from, and a suite
        resolves to the same tree wherever it is asked from. A path would not:
        prime-rl runs the orchestrator from its own directory, so a relative
        `tasks_dir` in a config silently finds nothing.
        """

        tasks_dir: Path | None = None
        """A task tree on this machine. Absolute, unless you enjoy surprises."""

        limit: int | None = None
        """Load at most this many tasks.

        A slice of a corpus, for a run that wants one. Loading is metadata only
        -- images are built when a rollout first provisions one -- so this no
        longer has to stand between a run and a corpus it cannot afford to
        build up front. The build timeout lives on the runtime, which is what
        does the building.
        """

        shuffle_seed: int | None = None
        """Shuffle selected tasks reproducibly before applying ``limit``.

        Prime-RL's standard sampler cycles in source order. Set a seed for a
        random corpus traversal; None preserves directory order. This fixes
        the order at load time and does not reshuffle at epoch boundaries.
        """

    return BrokerHarborConfig


def taskset_class():
    """The verifiers ``Taskset`` subclass that builds Dockerfile environments."""
    from verifiers.v1.taskset import Taskset
    from verifiers.v1.tasksets.harbor import HarborTaskset
    from verifiers.v1.tasksets.harbor.taskset import dataset_dir, parse_task

    from terminal_agents_rl.verifiers_scoring import StrictHarborTask

    config_cls = config_class()

    # The second base is load-bearing. verifiers finds a taskset's config class
    # by reading the generic parameter off its MRO, most-derived first --
    # inheriting `HarborTaskset` alone would hand back *its* binding to
    # `HarborConfig`, and every field added below would be rejected as an extra
    # input the moment a run named this taskset.
    class BrokerHarborTaskset(HarborTaskset, Taskset[StrictHarborTask, config_cls]):
        """Harbor tasks whose images are built by the broker as they are loaded."""

        Config = config_cls

        def load(self) -> Iterator[StrictHarborTask]:
            task_dirs = self._task_dirs()
            if self.config.shuffle_seed is not None:
                random.Random(self.config.shuffle_seed).shuffle(task_dirs)
            task_dirs = task_dirs[: self.config.limit]
            if not task_dirs:
                raise ValueError(
                    f"no harbor tasks found in {self._source()} (from "
                    f"{'suite ' + self.config.suite if self.config.suite else 'tasks_dir'}); "
                    "a relative tasks_dir resolves against the orchestrator's "
                    "working directory, not the config's -- name a suite instead"
                )

            # `ignore_dockerfile` is what stops verifiers raising on a Dockerfile
            # task. On its own it would run the task on the harness's image and
            # score nonsense; here it is the seam that lets us supply the image
            # verifiers could not build.
            parse_config = self.config.model_copy(update={"ignore_dockerfile": True})
            for idx, task_dir in enumerate(task_dirs):
                data = parse_task(task_dir, idx, parse_config)
                ref = ContextRef.for_task(task_dir)
                if data.image is None and ref is not None:
                    # `HarborData` is frozen, so the image is supplied by
                    # replacing the record rather than assigning into it.
                    data = data.model_copy(update={"image": str(ref)})
                yield StrictHarborTask(data, self.config.task)

        def _task_dirs(self) -> list[Path]:
            return _selected_task_dirs(self.config, dataset_dir)

        def _source(self) -> Path | str:
            return _source(self.config, dataset_dir)

    return BrokerHarborTaskset


def _selected_task_dirs(config, dataset_dir) -> list[Path]:
    """The task directories *config* selects, in Harbor's order.

    A suite is more than the tree it lives in: `tmax15k:light` and
    `tmax15k:short` share one tree and differ only by the predicate that picks
    tasks out of it. Walking the tree drops that predicate, which is how a run
    that asked for the slice with no torch stack to build spent its first
    minutes building one.
    """
    if config.suite is not None:
        dirs = _suite_task_dirs(config.suite)
    else:
        dirs = _task_dirs(config.tasks_dir or dataset_dir(config))
    if config.tasks is None:
        return dirs
    return _named_task_dirs(config.tasks, dirs, _source(config, dataset_dir))


def _named_task_dirs(names: list[str], dirs: list[Path], source: Path | str) -> list[Path]:
    """The directories of *names*, in the order they were named.

    A named list is a selection someone made, often ranked, and an adaptive
    sampler that draws its reserve in taskset order depends on that ranking
    surviving the load. A name the source does not hold is refused rather than
    dropped: a screened list that silently lost a third of its tasks would still
    start, and train on a pool nobody chose.
    """
    by_name = {d.name: d for d in dirs}
    missing = [name for name in names if name not in by_name]
    if missing:
        raise ValueError(f"{len(missing)} named tasks are not in {source}: {missing[:5]}")
    return [by_name[name] for name in names]


def _suite_task_dirs(suite: str) -> list[Path]:
    """The directories of the tasks *suite* keeps, not of the tree it lives in."""
    from terminal_agents_rl import suites

    selected = (Path(str(task.path)) for task in suites.get(suite).tasks)
    return [d for d in selected if (d / "instruction.md").is_file()]


def _source(config, dataset_dir) -> Path | str:
    """Where tasks were looked for, for an error message."""
    if config.suite is not None:
        return f"suite {config.suite!r}"
    return config.tasks_dir or dataset_dir(config)


def _task_dirs(root: Path) -> list[Path]:
    """Every Harbor task under *root*.

    A task directory is one holding both a ``task.toml`` and an
    ``instruction.md`` -- the same test verifiers applies, kept identical so a
    tree that loads there loads here.
    """
    return [
        config.parent
        for config in sorted(root.rglob("task.toml"))
        if (config.parent / "instruction.md").is_file()
    ]


def register() -> type:
    """Teach verifiers about this taskset, and return the class.

    The same outside-in extension :mod:`terminal_agents_rl.verifiers_runtime`
    performs, and for the same reason: verifiers is a vendored dependency of a
    submodule, so forking it to add one class would leave us maintaining two
    forks of a fast-moving upstream.
    """
    from verifiers.v1 import tasksets

    taskset_cls = taskset_class()
    tasksets.BrokerHarborTaskset = taskset_cls
    tasksets.BrokerHarborConfig = taskset_cls.Config
    return taskset_cls
