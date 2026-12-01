"""TMax's agent loop, as a verifiers harness.

The loop's own steps need a model and a container, but the rule that decides
whether a turn counts -- "exactly one call to `bash`" -- is pure, and it is the
part that quietly changes behaviour when it drifts. A turn wrongly accepted runs
a command the recipe never sanctioned; a turn wrongly rejected burns one of the
format-error budget and teaches the policy nothing.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from terminal_agents_rl import broker, vanillux, verifiers_harness

# verifiers lives in prime-rl's environment, not this project's -- it is vendored
# inside the submodule and pinned there. These skip rather than fail where it is
# absent, and run in full under prime-rl's selected environment, which is also
# where a prime-rl rollout would exercise them.
pytest.importorskip("verifiers", reason="verifiers is installed in prime-rl's environment")


def _message(*calls):
    """An assistant message carrying *calls*, shaped like the OpenAI client's."""
    return SimpleNamespace(
        tool_calls=[
            SimpleNamespace(
                id=f"call_{index}",
                function=SimpleNamespace(name=name, arguments=arguments),
            )
            for index, (name, arguments) in enumerate(calls)
        ]
        or None
    )


def describe_reading_a_turn():
    def it_takes_the_command_out_of_a_single_bash_call():
        call = verifiers_harness._one_bash_command(_message(("bash", '{"command": "ls -la"}')))
        assert call.script == "ls -la"
        assert call.call_id == "call_0"

    def it_rejects_a_turn_that_called_nothing():
        assert verifiers_harness._one_bash_command(_message()) is None

    def it_rejects_a_turn_that_called_twice():
        """The system prompt says exactly one; two is as malformed as none."""
        message = _message(("bash", '{"command": "ls"}'), ("bash", '{"command": "pwd"}'))
        assert verifiers_harness._one_bash_command(message) is None

    def it_rejects_a_tool_that_is_not_bash():
        assert verifiers_harness._one_bash_command(_message(("edit", "{}"))) is None

    def it_rejects_arguments_that_will_not_parse():
        """A half-written tool call has no command to run, so it is a format error."""
        assert verifiers_harness._one_bash_command(_message(("bash", '{"command":'))) is None

    def it_rejects_arguments_with_no_command_in_them():
        assert verifiers_harness._one_bash_command(_message(("bash", '{"timeout": 5}'))) is None


class _Runtime:
    """A runtime that records how it was called, or refuses outright."""

    def __init__(self, refusal: Exception | None = None):
        self.refusal = refusal
        self.calls: list[dict] = []

    async def run(self, argv, env, timeout_sec=None):
        self.calls.append({"argv": argv, "timeout_sec": timeout_sec})
        if self.refusal is not None:
            raise self.refusal
        return SimpleNamespace(stdout="ok", stderr="", exit_code=0)


def describe_running_one_command():
    """What a turn costs when the sandbox does not answer the way it should.

    Both of these are the same failure seen from two sides, and it is the
    expensive one: verifiers scores a rollout that finished and skips scoring
    one that raised, so anything escaping this function discards every turn of
    container work the episode had already paid for.
    """

    async def it_bounds_the_command_the_policy_asked_for():
        """The timeout is only real if the call site passes it.

        Left off, the broker runs the command until its client gives up and
        raises -- so an agent that types `sleep 600`, or an `apt-get` that waits
        on a prompt, ends the episode instead of getting an error back.
        """
        runtime = _Runtime()
        await verifiers_harness._bash(runtime, "sleep 600", 45)
        assert runtime.calls[0]["timeout_sec"] == 45

    async def it_hands_a_refusal_back_to_the_model_instead_of_raising():
        runtime = _Runtime(refusal=RuntimeError("broker said no"))
        answer = await verifiers_harness._bash(runtime, "ls", 45)
        assert "broker said no" in answer
        assert "(exit_code=" in answer


def describe_asking_the_policy():
    class _Client:
        def __init__(self, error):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
            self.error = error

        async def _create(self, **_kwargs):
            raise self.error

    async def it_ends_the_episode_when_the_sampler_refuses_a_turn():
        """A conversation past the context window is the ordinary case here.

        Sixty turns of command output overflow the window, the sampler answers
        400, and the episode has to end -- but end *finished*, so its verifier
        still runs and the trajectory is still worth a reward.
        """
        client = _Client(RuntimeError("maximum context length exceeded"))
        ctx = SimpleNamespace(model="policy", sampling=SimpleNamespace(as_kwargs=dict))
        assert await verifiers_harness._ask(client, ctx, []) is None

    async def it_stops_the_loop_rather_than_recording_a_turn_that_never_happened():
        """The call site, not just the helper: `_drive` must read the `None`.

        A loop that appended the refused turn anyway would send the trainer an
        assistant message with no content and no tool call.
        """
        client = _Client(RuntimeError("maximum context length exceeded"))
        ctx = SimpleNamespace(model="policy", sampling=SimpleNamespace(as_kwargs=dict))
        config = verifiers_harness.config_class()()
        messages = [{"role": "user", "content": "do the thing"}]
        await verifiers_harness._drive(config, client, ctx, _Runtime(), messages)
        assert len(messages) == 1


def describe_the_surface_it_presents():
    def it_reads_the_surface_from_the_shared_module():
        """Both backends read the surface from `vanillux`, and must keep doing so.

        A recipe comparison across frameworks is only meaningful if the agent
        surface is identical; if a backend grows its own copy of the prompt or
        the submit marker, the comparison measures the harness instead. Asserted
        against `vanillux` rather than against the TRL binding because this file
        also runs in prime-rl's environment, where TRL is not installed -- and a
        test that cannot run where the code runs is not covering it.
        """
        source = Path(verifiers_harness.__file__).read_text()
        assert "vanillux.SUBMIT_MARKER" in source
        assert "vanillux.SYSTEM_PROMPT" in source

    def it_tells_the_model_its_shell_is_stateful():
        """TMax's own schema says each command runs in a new subshell.

        Its instance template says the opposite, and the wrapper implements the
        opposite, so the schema is the stale half. A model told its shell is
        stateless re-establishes its working directory every turn.
        """
        assert "persistent" in vanillux.BASH_TOOL["function"]["description"]


def describe_the_shell_in_a_real_sandbox():
    """The four properties the recipe depends on, through the broker runtime.

    Marked `broker` because it starts a container:

        uv run pytest -m broker

    Every one of these is invisible when it breaks. A shell that silently stops
    being stateful just makes the agent slower; a wrapper that reports its own
    exit status instead of the command's makes every failure look like a
    success; and a command that hangs costs the episode's whole timeout.
    """

    @pytest.fixture
    async def shell():
        from terminal_agents_rl import verifiers_runtime

        runtime_cls = verifiers_runtime.register()
        harness_cls = verifiers_harness.register()
        runtime = runtime_cls(runtime_cls.Config(image="python:3.11-slim"), name="tarl-test")
        harness = harness_cls(harness_cls.Config())
        await runtime.start()
        await harness.setup(runtime)
        yield lambda command: verifiers_harness._bash(runtime, command, 60)
        await runtime.stop()

    @pytest.mark.broker
    @pytest.mark.skipif(
        not broker.unix_socket_available(), reason="no docker-sandbox-broker reachable"
    )
    async def it_carries_the_directory_and_environment_to_the_next_command(shell):
        await shell("mkdir -p /tmp/work && cd /tmp/work && export GREETING=hello")
        assert "/tmp/work" in (output := await shell("pwd && echo $GREETING"))
        assert "hello" in output

    @pytest.mark.broker
    @pytest.mark.skipif(
        not broker.unix_socket_available(), reason="no docker-sandbox-broker reachable"
    )
    async def it_reports_the_commands_exit_status_not_the_wrappers(shell):
        assert "(exit_code=3)" in await shell("exit 3")

    @pytest.mark.broker
    @pytest.mark.skipif(
        not broker.unix_socket_available(), reason="no docker-sandbox-broker reachable"
    )
    async def it_elides_output_too_long_to_hand_back(shell):
        output = await shell("python3 -c \"print('x'*40000)\"")
        assert len(output) < 40_000
        assert "too long" in output

    @pytest.mark.broker
    @pytest.mark.skipif(
        not broker.unix_socket_available(), reason="no docker-sandbox-broker reachable"
    )
    async def it_does_not_hang_on_a_command_that_reads_stdin(shell):
        """`cat` with no input would otherwise wait until the sandbox's deadline."""
        assert "(exit_code=" in await asyncio.wait_for(shell("cat"), timeout=60)
