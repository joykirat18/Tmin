"""Running verifiers rollouts in broker-provided sandboxes.

prime-rl generates its rollouts through `verifiers`, which provisions a sandbox
per episode from one of its own runtimes -- subprocess, Docker, Modal, Prime.
None of them work here. The Docker runtime shells out to the `docker` CLI
against a daemon socket, and this development container deliberately has no
socket: containers come from a separate broker over a Unix socket, so that a
training run cannot reach the host's Docker daemon.

That is the only thing standing between prime-rl and a real TMax episode, and it
is a small thing. A verifiers runtime is four operations -- start a box, run a
program in it, read a file, write a file -- and the broker offers exactly those.
This is the adapter.

It is the sibling of :mod:`terminal_agents_rl.broker`, which does the same job
for Harbor's environment interface, and it exists for the same reason: the
broker is out-of-tree, so neither framework knows about it, and both are extended
from outside rather than forked.
"""

from __future__ import annotations

import asyncio
import contextlib
import shlex
from functools import lru_cache
from pathlib import PurePosixPath
from threading import Lock
from typing import ClassVar, Literal

from terminal_agents_rl.task_images import (
    DEFAULT_BUILD_TIMEOUT_SEC,
    ContextImages,
    ContextRef,
)

#: The runtime's discriminator in verifiers' configuration union. Chosen to match
#: the environment type :mod:`terminal_agents_rl.broker` registers with Harbor,
#: so one name means one thing across both frameworks.
RUNTIME_TYPE = "local-broker"

#: Images built for this process's rollouts. Module-level because an env server
#: answers many episodes from one process, and every rollout of a task wants the
#: same image; the first to ask builds it and the rest wait on that build.
_IMAGES = ContextImages()

#: Sandboxes outlive their episode if a run is killed. The broker reclaims them
#: on this deadline, which is absolute rather than extended by activity, so it
#: has to exceed the longest episode: TMax allows 64 turns.
DEFAULT_TTL_SECONDS = 4 * 60 * 60


def _close_resources(client, sandbox) -> None:
    """Best-effort release, including when provisioning outlives cancellation."""
    for close in (getattr(sandbox, "delete", None), getattr(client, "close", None)):
        with contextlib.suppress(Exception):
            if close is not None:
                close()


class _ProvisionHandoff:
    """Exactly one owner must release resources across the thread/async boundary."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._abandoned = False
        self._resources = None

    def publish(self, resources) -> bool:
        with self._lock:
            if self._abandoned:
                return False
            self._resources = resources
            return True

    def abandon(self):
        with self._lock:
            self._abandoned = True
            resources, self._resources = self._resources, None
            return resources


async def _await_provision(create, handoff):
    try:
        return await asyncio.to_thread(create)
    except asyncio.CancelledError:
        resources = handoff.abandon()
        if resources is not None:
            # Submit synchronously: repeated cancellation cannot prevent
            # scheduling. A still-running creator releases its own late result.
            asyncio.get_running_loop().run_in_executor(None, _close_resources, *resources)
        raise


@lru_cache(maxsize=1)
def _config_classes():
    """The verifiers config classes this runtime extends.

    Imported inside a function because verifiers is installed in prime-rl's
    environment rather than this project's, so importing it at module scope would
    make this package unimportable everywhere else -- including in the tests.
    """
    from pydantic_config import BaseConfig
    from verifiers.v1.runtimes.base import BaseRuntimeInfo

    class BrokerConfig(BaseConfig):
        type: Literal["local-broker"] = "local-broker"
        image: str = "python:3.11-slim"
        """The box this runtime provisions: a tag to pull, or a build context.

        A Harbor task whose environment is a Dockerfile arrives as a
        :class:`~terminal_agents_rl.task_images.ContextRef` -- ``broker-context:``
        and a directory -- which `start` builds through the broker the first time
        a rollout needs it. That is the same shape verifiers' Prime runtime
        gives this field, where an image reference names something the platform
        auto-builds on first use rather than something it can already pull.
        """
        build_timeout_sec: float = DEFAULT_BUILD_TIMEOUT_SEC
        """How long to allow a task's image build. Ignored for a pullable tag."""
        workdir: str = "/app"
        # `TaskData.resources` speaks these units, so they are accepted whether or
        # not the broker enforces them; a task that declares a requirement should
        # not warn just because this runtime is in use.
        cpu: float | None = None
        memory: float | None = None
        """Gibibytes one sandbox may use, or None for whatever the host has.

        Worth setting for a training run. The corpus does not say which of its
        tasks allocate greedily, and reading their definitions does not reliably
        tell you either, so the way to survive one is to bound it rather than
        predict it: with a limit the container is OOM-killed and the episode
        ends normally, and without one a single task can take down a host
        carrying two dozen other sandboxes and a trainer.
        """
        gpu: str | None = None
        disk: float | None = None
        ttl_seconds: int = DEFAULT_TTL_SECONDS

    class BrokerRuntimeInfo(BrokerConfig, BaseRuntimeInfo):
        pass

    return BrokerConfig, BrokerRuntimeInfo


@lru_cache(maxsize=1)
def runtime_class():
    """The verifiers ``Runtime`` subclass, built against the installed verifiers.

    Built once and cached. verifiers selects a runtime by testing a config
    object against a config *class*, so handing out a second class would leave
    configs made from the first resolving to nothing.

    A class rather than a module-level definition for the same reason as
    :func:`_config_classes`: its base class is not importable outside prime-rl's
    environment.
    """
    from verifiers.v1.runtimes.base import ProgramResult, Runtime

    config_cls, info_cls = _config_classes()

    class BrokerRuntime(Runtime):
        """A verifiers runtime whose boxes come from the sandbox broker."""

        #: The broker is on this host, so URLs are exchanged without a tunnel.
        is_local: ClassVar[bool] = True

        Config = config_cls

        def __init__(self, config, name: str | None = None) -> None:
            super().__init__(name)
            self.config = config
            self.info = info_cls(**config.model_dump())
            self._client = None
            self._sandbox = None

        async def start(self) -> None:
            ref = ContextRef.parse(self.config.image)
            if ref is None:
                self._client, self._sandbox = await self._provision(self.config.image)
            else:
                self._client, self._sandbox = await self._provision_built(ref)
            # A Dockerfile's WORKDIR is created by the build; a bare image run
            # with a working directory it never declared has no such directory,
            # and every write into it fails. `python:3.11-slim` has no /app.
            await self._mkdir(self.config.workdir)

        async def _provision(self, image: str):
            from docker_sandbox_broker.models import CreateSandboxRequest, ResourceLimits

            from terminal_agents_rl.broker import sandbox_client

            handoff = _ProvisionHandoff()
            request = CreateSandboxRequest(
                image=image,
                run_id=self.name,
                ttl_seconds=self.config.ttl_seconds,
                resources=ResourceLimits(
                    cpus=self.config.cpu,
                    memory_mb=_mebibytes(self.config.memory),
                ),
            )

            def create():
                # Reuses the Harbor path's client so both frameworks resolve the
                # broker the same way -- one place knows about DSB_SOCKET.
                client = sandbox_client()
                try:
                    sandbox = client.create(request)
                except BaseException:
                    _close_resources(client, None)
                    raise
                if not handoff.publish((client, sandbox)):
                    _close_resources(client, sandbox)
                return client, sandbox

            # The broker client is synchronous; verifiers drives many episodes
            # concurrently on one event loop, so every call it makes goes to a
            # thread rather than blocking the others.
            return await _await_provision(create, handoff)

        async def _provision_built(self, ref: ContextRef):
            """Provision from *ref*'s image, rebuilding it if its tag has gone stale.

            The broker collects its least recently used images under disk
            pressure, so a tag built early in a run can name an image that no
            longer exists by the time the task comes round again. Nothing ever
            pushed that image anywhere, so the broker cannot recover it on its
            own -- it reports a failed pull of a tag no registry ever held, and
            the rollout dies for a reason that says nothing about the cause.

            Carrying the context reference rather than a tag is what makes this
            recoverable: the recipe is still here, so the image can simply be
            built again. The retry is unconditional because a create can fail
            for other reasons too, and one extra attempt is cheaper than
            deciding which failure this was from an error message.
            """
            timeout = self.config.build_timeout_sec
            tag = await _IMAGES.tag_for(ref, timeout)
            try:
                return await self._provision(tag)
            except Exception:
                _IMAGES.forget(ref, tag)
            return await self._provision(await _IMAGES.tag_for(ref, timeout))

        async def run(
            self, argv: list[str], env: dict[str, str], timeout_sec: int | None = None
        ) -> ProgramResult:
            """Run one program in the sandbox, for at most *timeout_sec*.

            ``< /dev/null`` is not incidental. A command that reads standard input
            inherits the exec channel's, which nothing ever writes to, and waits
            there until the episode's timeout -- indistinguishable from a slow
            task, and expensive at 64 turns. Closing it turns a hang into an
            immediate end-of-file.

            *timeout_sec* is the other half of that, and it is the caller's to
            supply because only the caller knows whose command this is. Without
            one the broker lets a command run until its own client gives up, and
            what the caller then gets is not a result but an exception -- which
            in a harness loop ends the episode and discards a container's worth
            of work that was already paid for. With one, a command that overruns
            comes back the way a failing command does: exit status 124 and a
            line saying so.
            """
            command = f"{shlex.join(argv)} < /dev/null"
            result = await asyncio.to_thread(
                self._box().process.exec,
                command,
                timeout=timeout_sec,
                cwd=self.config.workdir,
                env=self.process_env(env),
            )
            return ProgramResult(
                exit_code=result.exit_code,
                stdout=result.stdout or "",
                stderr=result.stderr or "",
            )

        async def _read(self, path: str) -> bytes:
            return await asyncio.to_thread(self._box().fs.download_file, path, binary=True)

        async def write(self, path: str, data: bytes) -> None:
            # The broker's upload writes a file into an existing directory and
            # 404s otherwise. verifiers writes scripts wherever a harness asks,
            # so the directory is this runtime's job rather than the caller's.
            await self._mkdir(str(PurePosixPath(path).parent))
            await asyncio.to_thread(self._box().fs.upload_file, data, path)

        async def _mkdir(self, directory: str) -> None:
            await asyncio.to_thread(self._box().process.exec, f"mkdir -p {shlex.quote(directory)}")

        def cleanup(self) -> None:
            """Release the sandbox. Best-effort and idempotent, as the base requires.

            Nothing but the broker's own time-to-live reclaims a leaked sandbox, so
            failing to delete one costs a container until then -- worth trying, not
            worth raising over during someone else's teardown.
            """
            sandbox, self._sandbox = self._sandbox, None
            client, self._client = self._client, None
            _close_resources(client, sandbox)

        def _box(self):
            if self._sandbox is None:
                raise RuntimeError(
                    f"{type(self).__name__} has no sandbox; it was never started or "
                    "has already been torn down."
                )
            return self._sandbox

    return BrokerRuntime


def _mebibytes(gibibytes: float | None) -> int | None:
    """*gibibytes* in the units the broker's resource limits are written in."""
    return None if gibibytes is None else int(gibibytes * 1024)


def register() -> type:
    """Teach verifiers about this runtime, and return the class.

    verifiers picks a runtime by matching a Pydantic discriminated union on a
    ``type`` field and then mapping the config class to a runtime class in a
    chain of ``isinstance`` checks. Both are closed, so a new runtime normally
    means editing verifiers -- which here is a vendored dependency of a
    submodule, and forking it would put us two forks deep on a fast-moving
    upstream to add one class.

    Widening the union alone is not enough, and the reason is worth stating
    because the failure is silent until a config is parsed. ``configs/agent.py``
    imports the union by value and annotates a field with it, so the moment that
    module is imported the field's schema is fixed -- and importing
    ``verifiers.v1.runtimes`` at all is what pulls it in, so there is no ordering
    that gets us in first. Rebinding the module attribute afterwards leaves
    ``AgentConfig`` still validating against the original four tags and rejecting
    ours as an unknown discriminator. So the field is repointed and its model
    rebuilt.

    Idempotent, because rollout workers import this more than once.
    """
    from typing import Annotated, Union

    from pydantic import Field
    from verifiers.v1 import runtimes

    runtime_cls = runtime_class()
    config_cls = runtime_cls.Config
    if getattr(runtimes, "_terminal_agents_rl_registered", False):
        return runtime_cls

    from typing import get_args

    # Captured before rebinding: the exact member sets a field must have been
    # annotated with to count as "the runtime union" during substitution.
    originals = (
        frozenset(get_args(runtimes.RuntimeConfig.__origin__)),
        frozenset(get_args(runtimes.RuntimeInfo.__origin__)),
    )
    widened = Annotated[
        Union[runtimes.RuntimeConfig.__origin__, config_cls],  # noqa: UP007 -- Annotated needs it
        Field(discriminator="type"),
    ]
    # The *info* union is separate from the config one and is what a finished
    # rollout is serialised through. Left alone it does not fail, it warns per
    # episode -- "Expected `SubprocessRuntimeInfo`, serialized value may not be
    # as expected" -- and writes whatever left-to-right union serialisation
    # happens to produce, which is a trace that misreports what it ran in.
    info_cls = runtime_cls(config_cls()).info.__class__
    runtimes.BrokerConfig = config_cls
    runtimes.BrokerRuntime = runtime_cls
    runtimes.BrokerRuntimeInfo = info_cls
    runtimes.RuntimeConfig = widened
    widened_info = Annotated[
        Union[runtimes.RuntimeInfo.__origin__, info_cls],  # noqa: UP007 -- Annotated needs it
        Field(discriminator="type"),
    ]
    runtimes.RuntimeInfo = widened_info
    _widen_config_fields(widened, widened_info, originals)

    original = runtimes._runtime_cls

    def resolve(config):
        return runtime_cls if isinstance(config, config_cls) else original(config)

    runtimes._runtime_cls = resolve
    runtimes._terminal_agents_rl_registered = True
    return runtime_cls


def _widen_config_fields(widened_config, widened_info, originals) -> None:
    """Let already-built models accept the new runtime.

    A Pydantic model compiles its annotations into a validator when the class is
    created, and it captures the union *object* rather than a name to look up
    later. So rebinding ``verifiers.v1.runtimes.RuntimeConfig`` afterwards
    changes nothing for any model that already exists, and there is no ordering
    that gets in first: importing ``verifiers.v1.runtimes`` at all is what pulls
    in the module that annotates the field.

    Repointing one model is not enough either. The runtime union appears on
    `AgentConfig`, on the wire copy of it, and -- as the *info* union -- on the
    `AgentInfo` a finished rollout is serialised through, which is a different
    process from the one that ran it. Miss that last one and every episode
    completes, is sent, and is rejected on arrival with "input tag
    'local-broker' does not match any of the expected tags"; the batch never
    fills, and the run dies claiming the tasks produced no output.

    So every loaded model is scanned for a field annotated with one of the old
    unions, in whatever shape it was written -- bare, or wrapped in
    ``Optional[Annotated[...]]`` -- and repointed at the wider one before the
    rebuild.
    """
    from pydantic import BaseModel

    models = list(dict.fromkeys(_loaded_config_models()))
    for model in models:
        for field in model.model_fields.values():
            replacement = _widened_annotation(
                field.annotation, originals, widened_config, widened_info
            )
            if replacement is not None:
                field.annotation = replacement
    # Children before parents, because a parent compiles its children's schemas
    # into its own: rebuilding it first only bakes in the stale ones. Repeating
    # unordered passes does not converge -- it was tried.
    for model in _deepest_first(models):
        if issubclass(model, BaseModel):
            with contextlib.suppress(Exception):
                model.model_rebuild(force=True)


def _deepest_first(models):
    """*models* ordered so that a model comes after everything it contains.

    A Pydantic model compiles the schemas of the models in its fields into its
    own, so rebuilding a parent before its children preserves exactly the stale
    schemas we are trying to replace. Cycles are possible (a trace that can
    contain a trace), so this is a depth ranking rather than a strict
    topological sort: it terminates, and it puts children first wherever there
    is an order to respect.
    """
    known = set(models)
    depth: dict = {}
    for model in models:
        _rank(model, frozenset(), known, depth)
    return sorted(models, key=lambda m: depth.get(m, 0))


def _rank(model, seen: frozenset, known: set, depth: dict) -> int:
    """How deep *model*'s containment goes, memoised into *depth*."""
    if model in depth:
        return depth[model]
    if model in seen:  # a cycle: stop descending
        return 0
    below = (_rank(child, seen | {model}, known, depth) for child in _contained(model, known))
    depth[model] = 1 + max(below, default=0)
    return depth[model]


def _contained(model, known: set) -> list:
    """The models of *known* that *model* holds in its own fields."""
    return [
        child
        for field in getattr(model, "model_fields", {}).values()
        for child in _models_within(field.annotation)
        if child in known and child is not model
    ]


def _widened_annotation(annotation, originals, widened_config, widened_info):
    """The annotation to use instead, or None when this field is unaffected."""
    from typing import Optional, get_args

    inner, optional = _without_optional(annotation)
    if inner is None:
        return None

    members = frozenset(get_args(inner))
    for original, widened in ((originals[0], widened_config), (originals[1], widened_info)):
        if members and members == original:
            return Optional[widened] if optional else widened
    return None


def _without_optional(annotation) -> tuple:
    """*annotation* stripped of `| None` and of `Annotated`, and whether it was optional.

    Returns `(None, False)` for a union this cannot make sense of -- one with
    more than a single non-None member -- which the caller reads as "leave this
    field alone".
    """
    from typing import Union, get_args, get_origin

    inner, optional = annotation, False
    if get_origin(inner) is Union and type(None) in get_args(inner):
        rest = [a for a in get_args(inner) if a is not type(None)]
        if len(rest) != 1:
            return None, False
        inner, optional = rest[0], True
    return getattr(inner, "__origin__", inner), optional


def _loaded_config_models():
    """Every Pydantic model the widened union could reach.

    Module attributes are not enough. The wire types are *parameterized*
    generics -- `Episode[WireTaskData, State, WireAgentConfig]` and the traces
    inside it -- and Pydantic compiles each parameterization into its own class
    with its own schema, held in its own cache rather than bound to a module. A
    scan of module namespaces repoints the base classes, leaves those untouched,
    and the rollout is still rejected on arrival with nothing to show why.

    So this starts from what the modules do export and walks the annotation
    graph, which reaches the parameterizations because something refers to them.
    """
    seen: set = set()
    stack = list(_module_level_models())
    while stack:
        model = stack.pop()
        if model in seen:
            continue
        seen.add(model)
        yield model
        for field in getattr(model, "model_fields", {}).values():
            stack.extend(_models_within(field.annotation))


def _module_level_models():
    """Pydantic models exported by verifiers or prime-rl, as a starting point."""
    import sys

    from pydantic import BaseModel

    for name, module in list(sys.modules.items()):
        if not (name.startswith("verifiers") or name.startswith("prime_rl")):
            continue
        for value in vars(module).values():
            if isinstance(value, type) and issubclass(value, BaseModel) and value is not BaseModel:
                yield value


def _models_within(annotation):
    """Every Pydantic model mentioned anywhere inside *annotation*."""
    from pydantic import BaseModel

    found = []
    stack = [annotation]
    while stack:
        current = stack.pop()
        if isinstance(current, type) and issubclass(current, BaseModel):
            found.append(current)
        stack.extend(_one_level_inside(current))
    return found


def _one_level_inside(annotation) -> list:
    """The annotations *annotation* is built out of, one level down.

    The three sources are the generic's origin, its arguments, and -- the one
    that is easy to miss -- a TypeVar's bound and default. A generic model
    annotates its field with the TypeVar rather than the model
    (`AgentInfo.config: AgentConfigT`), so without following those two,
    `AgentConfig` does not look like a child of `AgentInfo`, the pair rebuilds
    in arbitrary order, and the parent keeps the stale schema of the child it
    actually contains.
    """
    from typing import get_args

    candidates = [
        getattr(annotation, "__origin__", None),
        getattr(annotation, "__bound__", None),
        getattr(annotation, "__default__", None),
        *get_args(annotation),
    ]
    return [c for c in candidates if c is not None]
