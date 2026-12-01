"""The verifiers runtime that puts prime-rl's rollouts in broker sandboxes.

verifiers provisions a sandbox per episode from one of its own runtimes, none of
which work here: the Docker one needs a daemon socket this container
deliberately does not have. This is the adapter that lets prime-rl run a real
TMax episode at all, so it is worth knowing when it breaks.

The registration tests run anywhere. The one that provisions a container is
marked `broker`, like `test_harness_sandbox.py`:

    uv run pytest -m broker
"""

import asyncio
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from terminal_agents_rl import broker, task_images, verifiers_runtime, verifiers_taskset
from terminal_agents_rl.task_images import ContextRef

# verifiers lives in prime-rl's environment, not this project's -- it is vendored
# inside the submodule and pinned there. These skip rather than fail where it is
# absent, and run in full under prime-rl's selected environment, which is also
# where a prime-rl rollout would exercise them.
pytest.importorskip("verifiers", reason="verifiers is installed in prime-rl's environment")


def describe_cancelled_provisioning():
    @pytest.mark.asyncio
    async def it_releases_a_created_box_when_cancellation_wins_the_result_handoff(monkeypatch):
        deleted, closed = Event(), Event()
        sandbox = SimpleNamespace(delete=deleted.set)
        client = SimpleNamespace(create=lambda _request: sandbox, close=closed.set)
        monkeypatch.setattr(broker, "sandbox_client", lambda: client)
        original = asyncio.to_thread

        async def cancel_after_creation(func, *args, **kwargs):
            result = await original(func, *args, **kwargs)
            if func.__name__ == "create":
                asyncio.current_task().cancel()
                await asyncio.sleep(0)
            return result

        monkeypatch.setattr(asyncio, "to_thread", cancel_after_creation)
        runtime_cls = verifiers_runtime.register()
        runtime = runtime_cls(runtime_cls.Config(), name="handoff-cancellation-test")
        with pytest.raises(asyncio.CancelledError):
            await asyncio.create_task(runtime.start())
        assert await original(deleted.wait, 2)
        assert await original(closed.wait, 2)

    @pytest.mark.asyncio
    async def it_keeps_successful_resources_until_cleanup_and_releases_them_once(monkeypatch):
        deleted, closed = [], []
        sandbox = SimpleNamespace(
            delete=lambda: deleted.append(True),
            process=SimpleNamespace(exec=lambda _command: None),
        )
        client = SimpleNamespace(create=lambda _request: sandbox, close=lambda: closed.append(True))
        monkeypatch.setattr(broker, "sandbox_client", lambda: client)
        runtime_cls = verifiers_runtime.register()
        runtime = runtime_cls(runtime_cls.Config(), name="successful-provision-test")
        await runtime.start()
        assert not deleted and not closed
        runtime.cleanup()
        runtime.cleanup()
        assert deleted == closed == [True]

    @pytest.mark.asyncio
    async def it_deletes_a_sandbox_that_arrives_after_the_rollout_was_cancelled(monkeypatch):
        entered, release, deleted, closed = Event(), Event(), Event(), Event()
        sandbox = SimpleNamespace(delete=deleted.set)

        def create(_request):
            entered.set()
            assert release.wait(5), "test did not release provisioning"
            return sandbox

        client = SimpleNamespace(create=create, close=closed.set)
        monkeypatch.setattr(broker, "sandbox_client", lambda: client)
        runtime_cls = verifiers_runtime.register()
        runtime = runtime_cls(runtime_cls.Config(), name="cancelled-provision-test")
        task = asyncio.create_task(runtime.start())
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            runtime.cleanup()
        finally:
            release.set()
        assert await asyncio.to_thread(deleted.wait, 2), "late sandbox was leaked"
        assert await asyncio.to_thread(closed.wait, 2), "broker client was leaked"

    @pytest.mark.asyncio
    async def it_closes_the_client_when_creation_fails(monkeypatch):
        closed = Event()

        def create(_request):
            raise ValueError("provision failed")

        monkeypatch.setattr(
            broker, "sandbox_client", lambda: SimpleNamespace(create=create, close=closed.set)
        )
        runtime_cls = verifiers_runtime.register()
        runtime = runtime_cls(runtime_cls.Config(), name="failed-provision-test")
        with pytest.raises(ValueError, match="provision failed"):
            await runtime.start()
        assert closed.is_set()


def describe_naming_the_broker():
    def it_uses_one_name_across_both_frameworks():
        """Harbor calls it an environment type and verifiers a runtime type.

        They are the same thing -- a sandbox from the broker -- and a run whose
        configuration named it differently depending on which framework was
        driving would be needlessly confusing.
        """
        assert verifiers_runtime.RUNTIME_TYPE == broker.ENVIRONMENT_TYPE


def describe_registering_with_verifiers():
    def it_makes_verifiers_resolve_our_config_to_our_runtime():
        """The point of registration, and the part that silently rots.

        verifiers chooses a runtime class from a config object through a closed
        chain of `isinstance` checks. If our wrapper stops being consulted -- an
        upstream refactor of `_runtime_cls`, say -- configuration naming this
        runtime would quietly resolve to the subprocess one and run the agent's
        commands on the training host instead of in a container.
        """
        from verifiers.v1 import runtimes

        runtime_cls = verifiers_runtime.register()
        assert runtimes._runtime_cls(runtime_cls.Config()) is runtime_cls

    def it_leaves_the_other_runtimes_alone():
        from verifiers.v1 import runtimes

        verifiers_runtime.register()
        assert runtimes._runtime_cls(runtimes.DockerConfig()) is runtimes.DockerRuntime

    def it_can_be_registered_more_than_once():
        """Rollout workers import this per process, and some import it twice."""
        assert verifiers_runtime.register() is verifiers_runtime.register()


def describe_a_live_sandbox():
    """What only a real broker can answer."""

    @pytest.fixture
    async def runtime():
        runtime_cls = verifiers_runtime.register()
        started = runtime_cls(runtime_cls.Config(image="python:3.11-slim"), name="tarl-test")
        await started.start()
        yield started
        await started.stop()

    @pytest.mark.broker
    @pytest.mark.skipif(
        not broker.unix_socket_available(), reason="no docker-sandbox-broker reachable"
    )
    @pytest.mark.asyncio
    async def it_runs_a_program_and_moves_files(runtime):
        result = await runtime.run(["echo", "hello"], {})
        assert result.exit_code == 0
        assert result.stdout.strip() == "hello"

        # The working directory is not created by running an image that never
        # declared it, and every write into it fails until something does.
        await runtime.write("/app/note.txt", b"written\n")
        assert (await runtime.read("/app/note.txt")).strip() == b"written"


def describe_handing_a_finished_rollout_to_another_process():
    """The rollout runs in one process and is validated in another.

    An episode is produced by the env server and sent to the orchestrator, which
    rebuilds it from the wire. If the orchestrator's models do not know this
    runtime, every rollout completes, is sent, and is rejected on arrival:

        Input tag 'local-broker' found using 'type' does not match any of the
        expected tags: 'subprocess', 'docker', 'prime', 'modal'

    Nothing looks broken from either side -- the env log shows rewards, the
    orchestrator shows an empty batch -- and the run eventually dies claiming
    the tasks produced no output. It cost a full run to find, and the fix is
    invisible unless something asserts it.
    """

    def it_accepts_our_runtime_on_the_model_the_wire_uses():
        verifiers_runtime.register()  # puts `BrokerConfig` on the module below

        from verifiers.v1.configs.agent import AgentConfig
        from verifiers.v1.runtimes import BrokerConfig, BrokerRuntimeInfo
        from verifiers.v1.trace import AgentInfo

        info = AgentInfo(
            config=AgentConfig(runtime=BrokerConfig()),
            runtime=BrokerRuntimeInfo(type=verifiers_runtime.RUNTIME_TYPE),
        )
        assert info.runtime.type == verifiers_runtime.RUNTIME_TYPE

    def it_is_accepted_by_the_model_the_orchestrator_parses():
        """The whole boundary, in milliseconds, against the real wire types.

        This is the test that replaces waiting: reproducing this failure used to
        mean a model, containers, and a batch of 64-turn episodes -- an hour to
        learn that a discriminated union was one tag short. `RunResponse` is what
        the orchestrator validates a returned episode with, and it reaches the
        runtime through parameterized generics (`Episode[WireTaskData, State,
        WireAgentConfig]`), which are separate compiled classes from the ones the
        modules export. Widening only what a module exports leaves these behind.
        """
        from verifiers.v1.serve.types import RunResponse

        verifiers_runtime.register()
        broker = {"type": verifiers_runtime.RUNTIME_TYPE}
        payload = {
            "success": True,
            "error": None,
            "episode": {
                "id": "e1",
                "env": {"id": "tmax"},
                "ok": True,
                "errors": [],
                "task": {"data": {"idx": 0}},
                "traces": [
                    {
                        "agent": {
                            "config": {"runtime": broker},
                            "runtime": broker,
                            "name": "agent",
                            "trainable": True,
                        }
                    }
                ],
            },
        }
        try:
            RunResponse.model_validate(payload)
        except Exception as failure:  # noqa: BLE001 -- only the runtime tag matters here
            unknown_runtime = [line for line in str(failure).splitlines() if "local-broker" in line]
            assert not unknown_runtime, "the orchestrator would discard every rollout"

    def it_survives_a_round_trip_through_json():
        """Serialised by the env server, parsed by the orchestrator."""
        verifiers_runtime.register()  # puts `BrokerConfig` on the module below

        from verifiers.v1.configs.agent import AgentConfig
        from verifiers.v1.runtimes import BrokerConfig, BrokerRuntimeInfo
        from verifiers.v1.trace import AgentInfo

        original = AgentInfo(
            config=AgentConfig(runtime=BrokerConfig()),
            runtime=BrokerRuntimeInfo(type=verifiers_runtime.RUNTIME_TYPE),
        )
        assert AgentInfo.model_validate_json(original.model_dump_json()).runtime.type == (
            verifiers_runtime.RUNTIME_TYPE
        )


def describe_resolving_the_image_a_task_asked_for():
    def _provisions(monkeypatch, runtime_cls) -> list[str]:
        """Record the image each `start` would have provisioned from."""
        images: list[str] = []

        async def create(self, image):
            images.append(image)
            return "client", "sandbox"

        monkeypatch.setattr(runtime_cls, "_provision", create)
        monkeypatch.setattr(runtime_cls, "_mkdir", _noop)
        return images

    def it_provisions_a_pullable_tag_without_touching_the_broker(monkeypatch):
        monkeypatch.setattr(
            "terminal_agents_rl.task_images.build_context",
            lambda directory, timeout: pytest.fail("a pullable tag needs no build"),
        )
        runtime_cls = verifiers_runtime.runtime_class()
        images = _provisions(monkeypatch, runtime_cls)

        asyncio.run(runtime_cls(runtime_cls.Config(image="ubuntu:22.04")).start())

        assert images == ["ubuntu:22.04"]

    def it_builds_a_build_context_when_the_first_rollout_needs_one(tmp_path, monkeypatch):
        """The build that used to happen for every task before the run started."""
        environment = tmp_path / "task" / "environment"
        environment.mkdir(parents=True)
        (environment / "Dockerfile").write_text("FROM scratch\n")
        built = []

        def build(directory, timeout):
            built.append((directory, timeout))
            return "broker/host:abc"

        monkeypatch.setattr("terminal_agents_rl.task_images.build_context", build)
        runtime_cls = verifiers_runtime.runtime_class()
        images = _provisions(monkeypatch, runtime_cls)
        config = runtime_cls.Config(image=str(ContextRef(environment)), build_timeout_sec=123.0)

        asyncio.run(runtime_cls(config).start())

        assert images == ["broker/host:abc"]
        assert built == [(environment, 123.0)]


async def _noop(*_args, **_kwargs):
    return None


def describe_a_live_sandbox_for_a_task_that_ships_a_dockerfile():
    """The whole seam, against a real broker: taskset -> reference -> built box.

    Every other test here stubs the build. This one is the reason the seam
    exists -- a Harbor task whose environment is a Dockerfile has to end up in a
    container built from *that* Dockerfile, not in the runtime's default image
    scoring nonsense.
    """

    @pytest.mark.broker
    @pytest.mark.skipif(
        not broker.unix_socket_available(), reason="no docker-sandbox-broker reachable"
    )
    @pytest.mark.asyncio
    async def it_provisions_the_environment_the_task_declared():
        taskset_cls = verifiers_taskset.taskset_class()
        tasks = {t.data.name: t for t in taskset_cls(taskset_cls.Config(suite="dev")).load()}
        task = tasks["count-lines"]

        # What the taskset yields is a reference, not a tag: nothing was built
        # while loading, and no image of this name exists yet.
        assert ContextRef.parse(task.data.image) is not None

        runtime_cls = verifiers_runtime.register()
        runtime = runtime_cls(runtime_cls.Config(image=task.data.image), name="tarl-test")
        await runtime.start()
        try:
            # `data.txt` is COPYed in by this task's Dockerfile and exists in no
            # base image, so reading it proves which image the box came from.
            declared = (Path(task.data.task_dir) / "environment" / "data.txt").read_bytes()
            assert await runtime._read("/workspace/data.txt") == declared
        finally:
            await runtime.stop()


def describe_provisioning_from_an_image_the_broker_has_collected():
    """The failure this runtime has to survive on a long run.

    The broker collects least-recently-used images under disk pressure. A tag
    built early in a run can name an image that is gone by the time the task
    comes round again, and it was never pullable, so the broker reports a failed
    pull of a tag no registry ever held.
    """

    def _context(tmp_path):
        environment = tmp_path / "task" / "environment"
        environment.mkdir(parents=True)
        (environment / "Dockerfile").write_text("FROM scratch\n")
        return environment

    def it_rebuilds_the_image_and_provisions_anyway(tmp_path, monkeypatch):
        environment = _context(tmp_path)
        live = {"tag": None}
        builds = []

        def build(directory, timeout):
            builds.append(directory)
            live["tag"] = f"broker/host:{len(builds)}"
            return live["tag"]

        provisioned = []

        async def create(self, image):
            if image != live["tag"]:
                raise RuntimeError(f"could not pull image {image}")
            provisioned.append(image)
            return "client", "sandbox"

        monkeypatch.setattr("terminal_agents_rl.task_images.build_context", build)
        runtime_cls = verifiers_runtime.runtime_class()
        monkeypatch.setattr(runtime_cls, "_provision", create)
        config = runtime_cls.Config(image=str(ContextRef(environment)))

        stale = asyncio.run(verifiers_runtime._IMAGES.tag_for(ContextRef(environment)))
        live["tag"] = "broker/host:collected"  # the collector takes it
        asyncio.run(runtime_cls(config)._provision_built(ContextRef(environment)))

        assert stale not in provisioned
        assert provisioned == [live["tag"]]
        assert len(builds) == 2, "the collected image was built again"

    def it_gives_up_after_one_rebuild_rather_than_looping(tmp_path, monkeypatch):
        """A create that fails for any other reason must still surface."""
        environment = _context(tmp_path)
        monkeypatch.setattr(
            "terminal_agents_rl.task_images.build_context",
            lambda directory, timeout: "broker/host:tag",
        )

        async def refuse(self, image):
            raise RuntimeError("no capacity")

        runtime_cls = verifiers_runtime.runtime_class()
        monkeypatch.setattr(runtime_cls, "_provision", refuse)
        config = runtime_cls.Config(image=str(ContextRef(environment)))

        with pytest.raises(RuntimeError, match="no capacity"):
            asyncio.run(runtime_cls(config)._provision_built(ContextRef(environment)))


def describe_a_live_sandbox_whose_image_was_collected():
    @pytest.mark.broker
    @pytest.mark.skipif(
        not broker.unix_socket_available(), reason="no docker-sandbox-broker reachable"
    )
    @pytest.mark.asyncio
    async def it_rebuilds_and_provisions_against_a_real_broker(monkeypatch):
        """The footgun, end to end: a tag whose image the collector has taken.

        The first build answers with a tag naming no image, which is what a
        rollout sees when the broker has reclaimed one it built an hour ago.
        Nothing pushed that image anywhere, so the broker cannot fetch it back
        -- without the rebuild below, the rollout dies reporting a failed pull.
        """
        real_build = task_images.build_context
        collected = "docker-sandbox-broker/does-not-exist:01aaaaaaaaaaaaaaaaaaaaaaaa"
        calls = []

        def build(directory, timeout):
            calls.append(directory)
            return collected if len(calls) == 1 else real_build(directory, timeout)

        monkeypatch.setattr(task_images, "build_context", build)
        monkeypatch.setattr(verifiers_runtime, "_IMAGES", task_images.ContextImages())

        taskset_cls = verifiers_taskset.taskset_class()
        tasks = {t.data.name: t for t in taskset_cls(taskset_cls.Config(suite="dev")).load()}
        task = tasks["count-lines"]

        runtime_cls = verifiers_runtime.register()
        runtime = runtime_cls(runtime_cls.Config(image=task.data.image), name="tarl-test")
        await runtime.start()
        try:
            assert len(calls) == 2, "the collected image was built again"
            result = await runtime.run(["cat", "/workspace/data.txt"], {})
            assert result.exit_code == 0
        finally:
            await runtime.stop()
