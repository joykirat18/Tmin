"""The vanillux harness as a verifiers harness, for prime-rl's rollouts.

verifiers ships harnesses that install and drive a third-party agent program
inside the sandbox. TMax's harness is not a program -- it is a loop of "ask the
model, run the one bash command it asked for, hand back the output" -- so this
runs that loop in process, which the harness contract explicitly allows:

    a harness may run its loop in-process instead of launching a program, as
    long as every model call goes through `endpoint` + `secret`

That constraint is the whole integration. verifiers records the trace by
intercepting those calls, so a loop that talks to the endpoint gets its
trajectory logged step by step for free -- which is also the fix for the thing
TMax's own agent gets wrong. It writes `trajectory.json` once, in a `finally`,
as raw provider messages: an episode killed mid-run leaves nothing to look at,
and what it does write is not the format Harbor can read (Harbor wants ATIF, and
the agent leaves `SUPPORTS_ATIF` false, so trace export refuses it outright).
Going through the interception makes the recording incremental and in the
format the surrounding tooling already understands.

The agent surface itself -- prompts, the bash schema, truncation, the stateful
shell -- is :mod:`terminal_agents_rl.vanillux`, shared with the TRL environment,
so both backends show a policy the same thing.
"""

from __future__ import annotations

import json
import logging
from typing import Any, NamedTuple

from terminal_agents_rl import vanillux

_LOGGER = logging.getLogger(__name__)

#: Turns per episode. TMax uses 64.
DEFAULT_MAX_STEPS = 64

#: Seconds one command may run before the sandbox kills it.
#:
#: Has to stay under the broker client's own 300-second read timeout, or the
#: exec that was meant to be bounded raises instead of reporting status 124.
DEFAULT_COMMAND_TIMEOUT = 180

#: Consecutive malformed turns tolerated before the episode is abandoned. TMax
#: answers a malformed turn and lets the model try again; without a ceiling a
#: policy that never learns the format would spend all 64 turns failing to.
DEFAULT_MAX_FORMAT_ERRORS = 3

#: How long to wait for one generation. The client library's default is far too
#: short for this: at 65,536 tokens of context, with a dozen episodes sharing
#: one sampler, a single turn can take minutes. A timeout here does not retry
#: the turn -- it fails the trace, throwing away an episode's worth of container
#: work that had already been paid for.
DEFAULT_REQUEST_TIMEOUT = 1800.0


def config_class():
    """The harness's configuration, built against the installed verifiers."""
    from verifiers.v1.configs.harness import HarnessConfig

    class VanilluxHarnessConfig(HarnessConfig):
        max_steps: int = DEFAULT_MAX_STEPS
        command_timeout_sec: int = DEFAULT_COMMAND_TIMEOUT
        max_format_errors: int = DEFAULT_MAX_FORMAT_ERRORS
        request_timeout_sec: float = DEFAULT_REQUEST_TIMEOUT

    return VanilluxHarnessConfig


def harness_class():
    """The verifiers ``Harness`` subclass running TMax's loop."""
    from verifiers.v1.harness import Harness
    from verifiers.v1.runtimes import ProgramResult, Runtime

    config_cls = config_class()

    class VanilluxHarness(Harness[config_cls]):
        """TMax's agent loop, driven in process against a verifiers runtime."""

        Config = config_cls

        APPENDS_SYSTEM_PROMPT = True
        EXECUTES_CODE = True
        NEEDS_CONTAINER = True
        SUPPORTS_MCP = False

        async def setup(self, runtime: Runtime) -> None:
            """Install the wrapper that makes the shell stateful."""
            await runtime.write(vanillux.WRAPPER, vanillux.WRAPPER_SOURCE.encode())
            await runtime.run(["chmod", "+x", vanillux.WRAPPER], {})
            # Seed the saved state from the image's own working directory, so the
            # agent's first command starts where the Dockerfile left it rather
            # than at /.
            await runtime.run(
                ["sh", "-c", f"pwd > {vanillux.CWD_FILE} && export -p > {vanillux.ENV_FILE}"],
                {},
            )

        async def launch(
            self,
            ctx,
            trace,
            runtime: Runtime,
            endpoint: str,
            secret: str,
            mcp_urls: dict[str, str],
            data,
            **kwargs,
        ) -> ProgramResult:
            system_prompt, prompt = self.resolve_prompt(data)
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": system_prompt or vanillux.SYSTEM_PROMPT},
                {"role": "user", "content": vanillux.instruction(prompt)},
            ]
            client = _client(endpoint, secret, self.config.request_timeout_sec)
            await _drive(self.config, client, ctx, runtime, messages)
            # The loop is the rollout; there is no program whose exit code means
            # anything, and a failed episode is data on the trace rather than a
            # crash. So this reports the synthetic success the contract asks for.
            return ProgramResult(exit_code=0, stdout="", stderr="")

    return VanilluxHarness


def _client(endpoint: str, secret: str, request_timeout_sec: float):
    """The client every model call goes through.

    A long read timeout and a short connect one: a slow *generation* is normal
    here and must be waited out, while a sampler that is not listening should
    fail at once rather than after half an hour.
    """
    import httpx
    from openai import AsyncOpenAI

    return AsyncOpenAI(
        base_url=endpoint,
        api_key=secret,
        timeout=httpx.Timeout(request_timeout_sec, connect=10.0),
    )


async def _drive(config, client, ctx, runtime, messages: list[dict[str, Any]]) -> None:
    """TMax's loop: ask the model, run the one command it asked for, hand back the output.

    Module level rather than a method because it needs nothing of the harness
    but its config, and the class it would otherwise sit in is built inside a
    function -- which puts the whole loop's complexity on that function.
    """
    format_errors = 0
    for _ in range(config.max_steps):
        choice = await _ask(client, ctx, messages)
        if choice is None:
            return
        messages.append(choice.message.model_dump(exclude_none=True))

        command = _one_bash_command(choice.message)
        if command is None:
            format_errors += 1
            if format_errors >= config.max_format_errors:
                return
            messages.append(
                {
                    "role": "user",
                    "content": vanillux.FORMAT_ERROR_TEMPLATE.format(
                        error="no call to the `bash` tool"
                    ),
                }
            )
            continue

        format_errors = 0
        if vanillux.SUBMIT_MARKER in command.script:
            return
        messages.append(
            {
                "role": "tool",
                "tool_call_id": command.call_id,
                "content": await _bash(runtime, command.script, config.command_timeout_sec),
            }
        )


async def _ask(client, ctx, messages: list[dict[str, Any]]):
    """One generation, offering the policy the single tool TMax gives it.

    ``None`` when the sampler would not answer, which ends the episode rather
    than failing it. The difference is the whole trajectory: verifiers scores a
    rollout that finished and skips scoring one that raised, so a harness that
    lets a refused generation escape throws away every turn that came before it
    -- and the commonest refusal here is the ordinary one, a conversation that
    has grown past the model's context window after sixty turns of command
    output. verifiers has already recorded the failure against the call it
    intercepted, so ending quietly reports it as handled rather than hides it.
    """
    sampling = ctx.sampling.as_kwargs() if hasattr(ctx.sampling, "as_kwargs") else {}
    try:
        response = await client.chat.completions.create(
            model=ctx.model, messages=messages, tools=[vanillux.BASH_TOOL], **sampling
        )
    except Exception as error:  # noqa: BLE001 -- a refused turn ends the episode, not the rollout
        _LOGGER.warning("ending episode after a refused generation: %s", error)
        return None
    return response.choices[0]


async def _bash(runtime, command: str, timeout_sec: int) -> str:
    """One command through the stateful wrapper, truncated as TMax truncates.

    *timeout_sec* is what keeps a command the policy did not bound from costing
    the episode: the broker kills it and reports status 124, which the model
    reads as it reads any other failure and can act on. It is passed here rather
    than defaulted in the runtime because a per-turn budget is the harness's
    property, not the sandbox's -- the same runtime also runs this harness's own
    setup, which is not a turn.

    Anything the sandbox raises is answered the same way. A broker that refuses
    one exec is not a reason to discard the sixty turns before it, and the model
    can retry or work around a failed command; what it cannot do is come back
    from an exception that ended its episode unscored.
    """
    try:
        result = await runtime.run([vanillux.WRAPPER, command], {}, timeout_sec=timeout_sec)
    except Exception as error:  # noqa: BLE001 -- a failed command is data, not a crash
        _LOGGER.warning("sandbox refused a command: %s", error)
        return f"The sandbox could not run that command: {error}\n(exit_code=-1)"
    output = result.stdout or ""
    if result.stderr:
        output = f"{output}{result.stderr}"
    return f"{vanillux.truncate(output)}\n(exit_code={result.exit_code})".lstrip("\n")


class BashCall(NamedTuple):
    """The one bash call a turn is allowed to make."""

    call_id: str
    #: The shell command itself, already out of the call's JSON arguments.
    script: str


def _one_bash_command(message) -> BashCall | None:
    """The message's single ``bash`` call, or None if it did not make exactly one.

    "Exactly one" is the rule the system prompt states, so a turn calling two
    tools is as malformed as a turn calling none, and gets the same answer. A
    call whose arguments will not parse is malformed for the same reason: there
    is no command to run.
    """
    calls = getattr(message, "tool_calls", None) or []
    if len(calls) != 1 or calls[0].function.name != "bash":
        return None
    try:
        arguments = json.loads(calls[0].function.arguments or "{}")
    except json.JSONDecodeError:
        return None
    command = arguments.get("command")
    return BashCall(calls[0].id, command) if isinstance(command, str) else None


def register() -> type:
    """Teach verifiers about this harness, and return the class.

    The same outside-in registration the runtime and taskset use, and for the
    same reason: verifiers is a vendored dependency of a submodule.
    """
    from verifiers.v1 import harnesses

    harness_cls = harness_class()
    harnesses.VanilluxHarness = harness_cls
    harnesses.VanilluxHarnessConfig = harness_cls.Config
    return harness_cls
