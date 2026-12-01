"""The opt-in submission and budget contract, without a model or GPU."""

import asyncio
import copy
import json
import time
from types import SimpleNamespace

import pytest

from terminal_agents_rl import vanillux
from terminal_agents_rl import verifiers_harness_v2 as v2
from terminal_agents_rl.vanillux_v2_budget import Budget, BudgetConfig
from terminal_agents_rl.vanillux_v2_context import ContextGuard

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class Message:
    def __init__(self, script):
        self.tool_calls = [
            SimpleNamespace(
                id="call",
                function=SimpleNamespace(name="bash", arguments=json.dumps({"command": script})),
            )
        ]

    def model_dump(self, **kwargs):
        return {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in self.tool_calls
            ],
        }


class Client:
    def __init__(self, scripts, clock, durations=None):
        self.scripts = iter(scripts)
        self.durations = iter(durations or [])
        self.clock = clock
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        script = next(self.scripts)
        if isinstance(script, Exception):
            raise script
        self.clock.now += next(self.durations, 0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=Message(script))],
            usage=SimpleNamespace(
                completion_tokens=7, completion_tokens_details=SimpleNamespace(reasoning_tokens=3)
            ),
        )


class Runtime:
    def __init__(self, clock, error=None, exit_code=0):
        self.clock = clock
        self.error = error
        self.exit_code = exit_code
        self.calls = []

    async def run(self, argv, env, timeout_sec=None):
        self.calls.append((argv, timeout_sec))
        if self.error:
            raise self.error
        self.clock.now += timeout_sec
        return SimpleNamespace(stdout="output", stderr="", exit_code=self.exit_code)


CTX = SimpleNamespace(model="policy", sampling=SimpleNamespace(as_kwargs=dict))
SUBMIT = f"echo {vanillux.SUBMIT_MARKER}"


def context_config():
    return BudgetConfig(
        context_window_tokens=2048, context_warning_tokens=768, context_response_tokens=256
    )


def describe_vanillux_v2_context():
    async def it_counts_once_on_ordinary_turns_and_only_recounts_a_new_warning():
        from unittest.mock import AsyncMock

        count = AsyncMock(side_effect=[1400, 1450, 1450])
        guard = ContextGuard(context_config(), count)
        messages = [{"role": "user", "content": "task"}]
        assert await guard.prepare(messages)
        assert await guard.prepare(messages)
        assert count.await_count == 3
        assert sum("Context warning" in m["content"] for m in messages) == 1
        assert [a["warning_issued"] for a in guard.audit] == [True, False]

    async def it_never_warns_when_the_warning_is_turned_off():
        from unittest.mock import AsyncMock

        config = BudgetConfig(
            context_window_tokens=2048, context_warning_tokens=0, context_response_tokens=256
        )
        guard = ContextGuard(config, AsyncMock(return_value=1700))
        messages = [{"role": "user", "content": "task"}]
        assert await guard.prepare(messages)
        assert not any("Context warning" in m["content"] for m in messages)
        assert [a["warning_issued"] for a in guard.audit] == [False]

    async def it_bounds_only_new_tool_output_and_keeps_its_exit_status():
        async def count(messages):
            return sum(len(m["content"]) for m in messages)

        guard = ContextGuard(context_config(), count)
        messages = [
            {"role": "assistant", "content": "prior work"},
            {"role": "tool", "content": "x" * 10000 + "(exit_code=0)"},
        ]
        assert await guard.prepare(messages)
        assert guard.audit[-1]["clipped"]
        assert messages[0]["content"] == "prior work"
        assert "Output truncated for context budget" in messages[1]["content"]
        assert messages[1]["content"].endswith("(exit_code=0)")
        assert guard.audit[-1]["remaining_tokens"] >= 256

    async def it_stops_before_the_provider_when_context_is_exhausted():
        from unittest.mock import AsyncMock

        clock = Clock()
        budget = Budget(context_config(), clock=clock)
        budget.context = ContextGuard(budget.config, AsyncMock(return_value=2048))
        client = Client([], clock)
        await v2.drive(budget, client, CTX, Runtime(clock), [])
        assert budget.ending == "context_limit" and not budget.submitted
        assert not client.requests

    async def it_accepts_submission_after_a_context_warning_without_changing_sampling():
        from unittest.mock import AsyncMock

        clock = Clock()
        budget = Budget(context_config(), clock=clock)
        budget.context = ContextGuard(budget.config, AsyncMock(return_value=1500))
        client = Client([SUBMIT], clock)
        await v2.drive(budget, client, CTX, Runtime(clock), [])
        assert budget.submitted and budget.context.warned
        assert "max_tokens" not in client.requests[0]

    async def it_does_not_rewrite_an_oversized_initial_instruction():
        async def count(messages):
            return sum(len(m["content"]) for m in messages)

        guard = ContextGuard(context_config(), count)
        messages = [{"role": "user", "content": "x" * 3000}]
        assert not await guard.prepare(messages)
        assert messages[0]["content"] == "x" * 3000

    async def it_includes_slow_context_accounting_in_the_local_deadline():
        async def count(messages):
            await asyncio.Event().wait()

        budget = Budget(context_config())
        budget.config.agent_budget_sec = 0.02
        budget.context = ContextGuard(budget.config, count)
        client = Client([], Clock())
        await v2.drive(budget, client, CTX, Runtime(Clock()), [])
        assert budget.ending == "time_limit" and not client.requests


async def run(scripts, *, durations=None, runtime_error=None, exit_code=0, **config):
    clock = Clock()
    budget = Budget(BudgetConfig(**config), clock=clock)
    client = Client(scripts, clock, durations)
    runtime = Runtime(clock, runtime_error, exit_code)
    messages = v2.initial_messages(None, "Create a passing artifact")
    await v2.drive(budget, client, CTX, runtime, messages)
    return budget, client, runtime, messages


def describe_auto_submission():
    @pytest.mark.parametrize(
        "scripts,config",
        [
            (["true", "true"], {"max_steps": 2}),
            (["true"], {"durations": [101], "agent_budget_sec": 100, "final_response_sec": 20}),
        ],
    )
    async def it_marks_exhausted_budgets_gradeable_without_claiming_a_submission(scripts, config):
        budget, _, _, _ = await run(scripts, auto_submit=True, **config)
        budget.finalize()
        assert budget.ending in ("turn_limit", "time_limit")
        assert budget.auto_submitted and not budget.submitted

    async def it_leaves_an_explicit_submission_explicit():
        budget, _, _, _ = await run([SUBMIT], auto_submit=True, max_steps=1)
        budget.finalize()
        assert budget.submitted and not budget.auto_submitted

    def it_never_auto_submits_an_infrastructure_error():
        budget = Budget(BudgetConfig(auto_submit=True))
        budget.finalize()
        assert budget.ending == "infrastructure_error" and not budget.auto_submitted

    async def it_keeps_turn_exhaustion_ungraded_when_off():
        budget, _, _, _ = await run(["true", "true"], max_steps=2)
        budget.finalize()
        assert not budget.auto_submitted


def describe_vanillux_v2_budget():
    def it_preserves_the_existing_initial_prompts():
        assert v2.initial_messages(None, "task") == [
            {"role": "system", "content": vanillux.SYSTEM_PROMPT},
            {"role": "user", "content": vanillux.instruction("task")},
        ]

    async def it_warns_before_the_last_turn_and_accepts_explicit_submission():
        budget, client, runtime, messages = await run(["true", SUBMIT], max_steps=2)
        assert budget.ending == "submitted" and budget.submitted
        assert (
            "This is your final turn and you must submit"
            in client.requests[-1]["messages"][-1]["content"]
        )
        assert len(runtime.calls) == 1
        assert sum(m["role"] == "assistant" for m in messages) == 2
        assert budget.generated_tokens == 14 and budget.reasoning_tokens == 6

    async def it_keeps_turn_exhaustion_as_an_unsubmitted_outcome():
        budget, _, _, messages = await run(["true", "true"], max_steps=2)
        assert budget.ending == "turn_limit" and not budget.submitted
        assert all(SUBMIT not in json.dumps(m) for m in messages if m["role"] == "assistant")

    async def it_does_not_mistake_a_marker_inside_other_work_for_submission():
        budget, _, runtime, _ = await run([f"printf '{SUBMIT}'"], max_steps=1)
        assert not budget.submitted and len(runtime.calls) == 1

    async def it_currently_executes_quoted_submission_without_recognizing_marker_output():
        class MarkerRuntime(Runtime):
            async def run(self, argv, env, timeout_sec=None):
                result = await super().run(argv, env, timeout_sec)
                result.stdout = vanillux.SUBMIT_MARKER
                return result

        clock = Clock()
        budget = Budget(BudgetConfig(), clock=clock)
        runtime = MarkerRuntime(clock)
        message = Message(f'echo "{vanillux.SUBMIT_MARKER}"')
        response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
        messages = []
        ended = await v2.act(budget, response, runtime, messages)
        assert not ended and not budget.submitted
        assert len(runtime.calls) == 1
        assert vanillux.SUBMIT_MARKER in messages[-1]["content"]

    @pytest.mark.parametrize("mode", ["exact_command", "output_marker"])
    @pytest.mark.parametrize(
        "script", [f'echo "{vanillux.SUBMIT_MARKER}"', f"cd /home/user && {SUBMIT}"]
    )
    async def it_recognizes_compound_submission_output_only_in_the_opt_in_mode(mode, script):
        class MarkerRuntime(Runtime):
            async def run(self, argv, env, timeout_sec=None):
                result = await super().run(argv, env, timeout_sec)
                # Match old detection before observation truncation, including stderr.
                result.stderr = "x" * 6000 + vanillux.SUBMIT_MARKER + "x" * 6000
                return result

        clock = Clock()
        budget = Budget(BudgetConfig(submission_mode=mode), clock=clock)
        runtime = MarkerRuntime(clock)
        response = SimpleNamespace(choices=[SimpleNamespace(message=Message(script))])
        ended = await v2.act(budget, response, runtime, [])
        assert ended == budget.submitted == (mode == "output_marker")
        assert len(runtime.calls) == 1
        assert budget.commands[-1]["submission_marker_in_output"]

    async def it_does_not_submit_from_command_text_alone_in_output_marker_mode():
        budget, _, runtime, _ = await run([SUBMIT], max_steps=1, submission_mode="output_marker")
        assert not budget.submitted and budget.ending == "turn_limit"
        assert len(runtime.calls) == 1

    async def it_shortens_commands_only_for_kill_grace_and_overhead():
        budget, client, runtime, _ = await run(
            ["sleep 999", SUBMIT],
            durations=[60, 1],
            agent_budget_sec=100,
            final_response_sec=20,
            max_steps=2,
        )
        assert runtime.calls[0][1] == 25  # 100 - 60 - 10 - 5
        assert budget.submitted
        final_notice = client.requests[-1]["messages"][-1]["content"]
        assert "This is your final turn and you must submit" in final_notice
        assert "seconds remaining" not in final_notice

    async def it_allows_commands_inside_the_time_warning_window():
        budget, _, runtime, _ = await run(
            ["sleep 999", SUBMIT],
            durations=[80, 1],
            agent_budget_sec=100,
            final_response_sec=20,
            max_steps=2,
        )
        assert runtime.calls[0][1] == 5 and budget.submitted

    async def it_warns_on_time_even_with_many_turns_left():
        budget, client, _, _ = await run(
            ["true", SUBMIT],
            durations=[80, 1],
            agent_budget_sec=100,
            final_response_sec=20,
            max_steps=64,
        )
        assert budget.submitted and budget.warnings[0]["step"] == 2
        assert "Time warning" in client.requests[-1]["messages"][-1]["content"]

    async def it_lets_a_pending_model_request_use_the_warning_window():
        budget = Budget(BudgetConfig(), clock=time.monotonic)
        # Scale the model-only test without waiting out the production command reserves.
        budget.config.agent_budget_sec = 0.2
        budget.config.final_response_sec = 0.1
        client = Client([SUBMIT], Clock())
        requests = []

        async def create(**kwargs):
            requests.append(copy.deepcopy(kwargs))
            await asyncio.sleep(0.12)
            return await client.create(**kwargs)

        client.chat.completions.create = create
        messages = []
        await v2.drive(budget, client, CTX, Runtime(Clock()), messages)
        assert budget.submitted and len(requests) == 1
        assert not budget.warnings
        assert sum(message["role"] == "assistant" for message in messages) == 1
        assert budget.generated_tokens == 7

    async def it_warns_once_and_allows_further_work_before_later_submission():
        budget, client, runtime, _ = await run(
            ["true", "true", "true", SUBMIT],
            durations=[80, 1, 1, 1],
            agent_budget_sec=100,
            final_response_sec=20,
        )
        assert budget.submitted and len(client.requests) == 4
        assert len(budget.warnings) == 1
        assert budget.warnings[0]["kind"] == "time"
        assert len(runtime.calls) == 1
        assert "command termination" in client.requests[-1]["messages"][-1]["content"]

    async def it_distinguishes_the_last_turn_from_an_earlier_time_warning():
        budget, _, _, _ = await run(
            ["true", "true", SUBMIT],
            durations=[80, 1, 1],
            agent_budget_sec=100,
            final_response_sec=20,
            max_steps=3,
        )
        assert [w["kind"] for w in budget.warnings] == ["time", "turn"]
        assert budget.submitted

    async def it_executes_multiple_quick_commands_after_the_time_warning():
        clock = Clock()
        budget = Budget(BudgetConfig(), clock=clock)
        clock.now = 1020
        client = Client(["true", "true", SUBMIT], clock, durations=[1, 1, 1])
        calls = []

        async def quick(argv, env, timeout_sec):
            calls.append(timeout_sec)
            return SimpleNamespace(stdout="", stderr="", exit_code=0)

        await v2.drive(budget, client, CTX, SimpleNamespace(run=quick), [])
        assert calls == [104, 103]
        assert len(budget.warnings) == 1 and budget.submitted

    async def it_stops_at_the_local_deadline_after_non_submitting_warned_actions():
        budget, client, _, _ = await run(
            ["true", "true", "true"],
            durations=[80, 5, 11],
            agent_budget_sec=100,
            final_response_sec=20,
        )
        assert len(client.requests) == 3 and len(budget.warnings) == 1
        assert budget.ending == "time_limit" and not budget.submitted

    async def it_rejects_a_submission_received_after_the_deadline():
        budget, _, _, _ = await run(
            [SUBMIT], durations=[101], agent_budget_sec=100, final_response_sec=20, max_steps=1
        )
        assert budget.ending == "time_limit" and not budget.submitted

    @pytest.mark.parametrize("error", [RuntimeError("provider down"), TimeoutError("provider I/O")])
    async def it_does_not_swallow_provider_failures(error):
        with pytest.raises(type(error), match=str(error)):
            await run([error])

    async def it_does_not_swallow_broker_failures():
        with pytest.raises(RuntimeError, match="broker down"):
            await run(["true"], runtime_error=RuntimeError("broker down"))

    @pytest.mark.parametrize("status", [1, 124, 137])
    async def it_returns_command_failures_and_timeout_statuses_as_tool_feedback(status):
        budget, client, _, _ = await run(["false", SUBMIT], exit_code=status)
        assert f"exit_code={status}" in client.requests[-1]["messages"][-1]["content"]
        assert budget.submitted

    @pytest.mark.parametrize("args", ["[]", "null", "3", '"text"', "{broken"])
    def it_handles_non_object_tool_arguments_as_format_errors(args):
        message = Message("true")
        message.tool_calls[0].function.arguments = args
        assert v2.bash_call(message) is None

    async def it_answers_every_malformed_tool_call_before_the_next_model_request():
        message = Message("true")
        message.tool_calls.append(
            SimpleNamespace(id="second", function=SimpleNamespace(name="unknown", arguments="{}"))
        )
        response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
        messages = []
        await v2.act(Budget(BudgetConfig()), response, Runtime(Clock()), messages)
        assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["call", "second"]

    @pytest.mark.parametrize("rerender", [False, True])
    async def it_renames_a_rejected_call_only_when_asked_and_answers_it_under_that_id(rerender):
        class Config(BudgetConfig):
            rerender_rejected_turns: bool = rerender

        message = Message("true")
        message.tool_calls[0].function.arguments = "{}"
        response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
        messages = []
        await v2.act(Budget(Config()), response, Runtime(Clock()), messages)
        expected = f"{v2.REJECTED_CALL_PREFIX}call" if rerender else "call"
        assert messages[0]["tool_calls"][0]["id"] == expected
        assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == [expected]

    async def it_leaves_accepted_calls_untouched_when_re_rendering_rejected_turns():
        class Config(BudgetConfig):
            rerender_rejected_turns: bool = True

        clock = Clock()
        budget = Budget(Config(), clock=clock)
        client = Client(["true", SUBMIT], clock)
        messages = v2.initial_messages(None, "Create a passing artifact")
        await v2.drive(budget, client, CTX, Runtime(clock), messages)
        assert all(
            call["id"] == "call"
            for request in client.requests
            for m in request["messages"]
            for call in m.get("tool_calls", [])
        )
        assert budget.submitted

    @pytest.mark.parametrize(
        "config",
        [
            {"max_steps": 0},
            {"command_timeout_sec": 300},
            {"agent_budget_sec": float("inf")},
            {"agent_budget_sec": 130},
            {"cleanup_reserve_sec": 0},
            {"context_window_tokens": 16384},
            {"context_window_tokens": 65536, "context_response_tokens": 16384},
            {
                "context_window_tokens": 2048,
                "context_response_tokens": 2048,
                "context_warning_tokens": 0,
            },
        ],
    )
    def it_rejects_invalid_budgets(config):
        with pytest.raises(ValueError):
            BudgetConfig(**config)

    async def it_bounds_a_silent_model_and_creates_no_assistant_message():
        clock = Clock()
        budget = Budget(BudgetConfig(), clock=clock)
        budget.config.agent_budget_sec = 0.01
        budget.config.max_steps = 1

        async def silent(**kwargs):
            await asyncio.Event().wait()

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=silent)))
        messages = []
        await v2.drive(budget, client, CTX, Runtime(clock), messages)
        assert budget.ending == "time_limit"
        assert [m["role"] for m in messages] == ["user"]
