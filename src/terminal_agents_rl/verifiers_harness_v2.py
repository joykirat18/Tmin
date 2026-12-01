"""Vanillux v2: explicit submission and locally bounded, valid budget outcomes."""

from __future__ import annotations

import asyncio
import json

from terminal_agents_rl import vanillux, verifiers_harness
from terminal_agents_rl.vanillux_v2_budget import INFO_KEY, Budget, BudgetConfig
from terminal_agents_rl.vanillux_v2_context import AUTO_SUBMIT_CONTEXT_WARNING, context_guard

#: Vanillux v2's own wrapper. The same restore-run-save cycle as
#: ``vanillux.WRAPPER_SOURCE``, except that each command gets a fresh output
#: file, removed once printed. With one shared file, a background process the
#: agent started keeps that file open at its own offset; the next command
#: truncates the file, the background process writes past the new end, and that
#: command's output arrives behind a run of NUL bytes plus the background log.
#: With a file per command the background process writes to its own orphan.
WRAPPER = "/tmp/.terminal_agent_bash_v2"
WRAPPER_SOURCE = f"""#!/bin/bash
set -a
source {vanillux.ENV_FILE} 2>/dev/null || true
set +a
cd "$(cat {vanillux.CWD_FILE} 2>/dev/null)" 2>/dev/null || true
__tarl_out={vanillux.OUT_FILE}.$$
eval "$1" < /dev/null > "$__tarl_out" 2>&1
_status=$?
export -p > {vanillux.ENV_FILE} 2>/dev/null || true
pwd > {vanillux.CWD_FILE}
cat "$__tarl_out"
rm -f "$__tarl_out"
exit $_status
"""


def config_class():
    from verifiers.v1.configs.harness import HarnessConfig

    class VanilluxV2Config(HarnessConfig, BudgetConfig):
        id: str = "tarl-vanillux-v2"
        rerender_rejected_turns: bool = False
        """Re-render history after a rejected tool call instead of reusing its sampled tokens.

        The train client normally bridges each request from the previous turn's exact tokens,
        so a malformed call stays in context verbatim and a policy that slipped can copy it.
        Turning this on re-renders that turn from its parsed message, as Vanillux v1 does. For
        evaluating policies not trained with this harness; training keeps exact tokens.
        """

    return VanilluxV2Config


def harness_class():
    from verifiers.v1.harness import Harness
    from verifiers.v1.runtimes import ProgramResult

    config_cls = config_class()
    legacy_cls = verifiers_harness.harness_class()

    class VanilluxV2Harness(legacy_cls, Harness[config_cls]):
        Config = config_cls

        async def setup(self, runtime) -> None:
            """Install v1's state files, then v2's own wrapper beside v1's."""
            await super().setup(runtime)
            await runtime.write(WRAPPER, WRAPPER_SOURCE.encode())
            await runtime.run(["chmod", "+x", WRAPPER], {})

        async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data, **kwargs):
            validate_pairing(self.config, trace, data)
            system, prompt = self.resolve_text_prompt(data)
            messages = initial_messages(system, prompt)
            client = verifiers_harness._client(endpoint, secret, self.config.agent_budget_sec)
            # Retries stay inside the local deadline; see BudgetConfig.model_retries.
            client = client.with_options(max_retries=self.config.model_retries)
            budget = Budget(self.config)
            warning = AUTO_SUBMIT_CONTEXT_WARNING if self.config.auto_submit else None
            try:
                budget.context = context_guard(self.config, trace, ctx, warning=warning)
                await drive(budget, client, ctx, CommandRuntime(runtime), messages)
            finally:
                budget.finalize()
                budget.record(trace)
                async with asyncio.timeout(self.config.cleanup_reserve_sec):
                    await client.close()
            return ProgramResult(exit_code=0, stdout="", stderr="")

    return VanilluxV2Harness


class CommandRuntime:
    """Attribute broker failures at their source without changing the v1 runtime."""

    def __init__(self, runtime):
        self.runtime = runtime

    async def run(self, argv, env, timeout_sec):
        from verifiers.v1.errors import SandboxError, boundary

        async with boundary(SandboxError, "Vanillux v2 sandbox command"):
            return await self.runtime.run(argv, env, timeout_sec=timeout_sec)


def validate_pairing(config, trace, data):
    from verifiers.v1.errors import HarnessError

    if getattr(data, "submission_contract", None) != INFO_KEY:
        raise HarnessError("Vanillux v2 requires the tarl-vanillux-v2 taskset")
    agent = trace.agent.config
    hard = agent.timeout.rollout
    if hard is None:
        hard = data.timeout.agent
    if hard is None or config.agent_budget_sec + config.cleanup_reserve_sec >= hard:
        raise HarnessError(
            "framework rollout timeout must exceed agent budget plus cleanup reserve"
        )
    if agent.max_turns is not None and agent.max_turns < config.max_steps:
        raise HarnessError("framework max_turns must allow every v2 turn including submission")


def initial_messages(system, prompt):
    """Preserve v1's initial surface; budget warnings arrive only during the loop."""
    return [
        {"role": "system", "content": system or vanillux.SYSTEM_PROMPT},
        {"role": "user", "content": vanillux.instruction(prompt)},
    ]


async def drive(budget, client, ctx, runtime, messages):
    for step in range(budget.config.max_steps):
        if await turn(budget, client, ctx, runtime, messages, step):
            return
    budget.ending = "turn_limit"


async def turn(budget, client, ctx, runtime, messages, step):
    if budget.remaining <= 0:
        budget.ending = "time_limit"
        return True
    budget.warn(messages, step)
    response = await ask(budget, client, ctx, messages)
    if response is None:
        if budget.ending != "context_limit":
            budget.ending = "time_limit"
        return True
    return await act(budget, response, runtime, messages)


async def ask(budget, client, ctx, messages):
    sampling = ctx.sampling.as_kwargs() if hasattr(ctx.sampling, "as_kwargs") else {}
    started = budget.clock()
    deadline = asyncio.timeout(budget.model_timeout())
    try:
        async with deadline:
            if budget.context and not await budget.context.prepare(messages):
                budget.ending = "context_limit"
                return None
            response = await client.chat.completions.create(
                model=ctx.model, messages=messages, tools=[vanillux.BASH_TOOL], **sampling
            )
        budget.record_usage(response.usage)
        return response
    except TimeoutError:
        if not deadline.expired():
            raise
        return None
    finally:
        budget.model_seconds += budget.clock() - started


def bash_call(message):
    # v1's parser assumes JSON is an object; v2 treats all malformed JSON shapes
    # as policy format errors, without changing v1's behavior.
    try:
        return verifiers_harness._one_bash_command(message)
    except (AttributeError, TypeError, json.JSONDecodeError):
        return None


async def act(budget, response, runtime, messages):
    message = response.choices[0].message
    messages.append(message.model_dump(exclude_none=True))
    if budget.remaining <= 0:
        budget.ending = "time_limit"
        return True
    command = bash_call(message)
    if command is None:
        if getattr(budget.config, "rerender_rejected_turns", False):
            rename_rejected_calls(messages[-1])
        reject_turn(messages, messages[-1])
        return False
    if (
        budget.config.submission_mode == "exact_command"
        and command.script.strip() == f"echo {vanillux.SUBMIT_MARKER}"
    ):
        budget.submitted = True
        budget.ending = "submitted"
        return True
    timeout = budget.command_timeout()
    output = "Command not started: insufficient time for command termination before the deadline."
    if timeout > 0:
        output = await bash(budget, runtime, command.script, timeout)
    messages.append({"role": "tool", "tool_call_id": command.call_id, "content": output})
    return budget.submitted


REJECTED_CALL_PREFIX = "rejected-"


def rename_rejected_calls(message):
    """Give a rejected turn's tool calls new ids, so the next request re-renders that turn.

    The trace graph matches history by message hash, which includes tool-call ids, while the
    chat template does not render them. A renamed call therefore stops the train client from
    bridging past this turn: it re-renders the parsed message (an empty call) instead of
    replaying the sampled malformed tokens, without changing any other prompt text.
    """
    for call in message.get("tool_calls") or []:
        call["id"] = f"{REJECTED_CALL_PREFIX}{call['id']}"


def reject_turn(messages, message):
    """Answer every malformed tool call so the next request remains valid."""
    feedback = vanillux.FORMAT_ERROR_TEMPLATE.format(
        error="expected exactly one bash call with a string command"
    )
    calls = message.get("tool_calls") or []
    if not calls:
        messages.append({"role": "user", "content": feedback})
    for call in calls:
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": feedback})


TRUNCATED = """\
[Output truncated: {total:,} characters; showing the first {head:,} and the last {tail:,}.]
To see what you need without filling your context:
- Text and logs: `wc -l`, `head -n N`, `tail -n N`, `sed -n 'A,Bp'`, or `grep -n PATTERN`.
- Tables and JSON: query them (`awk`, `cut`, `jq`, `python3 -c`) instead of printing them.
- Binary files: `file`, `strings FILE | head`, or `xxd -s OFFSET -l LEN FILE`; \
never `cat` or `head` them.
- Noisy commands (builds, installs, tests): redirect to a file \
(`cmd > /tmp/log 2>&1`), then `tail` or `grep` it."""


def render(config, output: str) -> str:
    """One command's output as the model sees it: TMax's truncation unless a cap is set."""
    limit = config.max_output_chars
    if limit is None:
        return vanillux.truncate(output)
    if len(output) <= limit:
        return output
    head = limit // 2
    tail = limit - head
    notice = TRUNCATED.format(total=len(output), head=head, tail=tail)
    omitted = len(output) - head - tail
    return (
        f"{notice}\n\n{output[:head]}\n---- {omitted:,} characters omitted ----\n{output[-tail:]}"
    )


async def bash(budget, runtime, command, timeout):
    started = budget.clock()
    record = {
        "started_sec": budget.elapsed,
        "timeout_sec": timeout,
        "status": "infrastructure_error",
    }
    budget.commands.append(record)
    try:
        # Await the broker's timeout + TERM/KILL grace; cancellation of this
        # client await does not kill the remote process. Teardown is the backstop.
        result = await runtime.run([WRAPPER, command], {}, timeout_sec=timeout)
        record.update(exit_code=result.exit_code, status="completed")
        output = (result.stdout or "") + (result.stderr or "")
        # Native TMax separates nonempty stdout/stderr with a newline.
        marker_output = "\n".join(part for part in (result.stdout, result.stderr) if part)
        record["submission_marker_in_output"] = vanillux.SUBMIT_MARKER in marker_output
        if (
            budget.config.submission_mode == "output_marker"
            and record["submission_marker_in_output"]
        ):
            budget.submitted = True
            budget.ending = "submitted"
        return f"{render(budget.config, output)}\n(exit_code={result.exit_code})".lstrip("\n")
    finally:
        duration = budget.clock() - started
        record["duration_sec"] = duration
        budget.tool_seconds += duration
