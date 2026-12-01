"""Vanillux v2 at framework scoring, training, and broker call sites."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from terminal_agents_rl import broker, vanillux
from terminal_agents_rl import verifiers_harness_v2 as v2
from terminal_agents_rl.vanillux_v2_budget import INFO_KEY, Budget, BudgetConfig

vf = pytest.importorskip("verifiers.v1")
pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def task():
    from terminal_agents_rl.verifiers_taskset_v2 import taskset_class

    cls = taskset_class()
    return next(cls(cls.Config(suite="dev")).load())


def trace_for(task, submitted=False):
    return vf.Trace(
        task=vf.TraceTask(type=type(task).__name__, data=task.data),
        agent=vf.AgentInfo(config=vf.AgentConfig(timeout={"rollout": 1200})),
        info={
            INFO_KEY: {
                "submitted": submitted,
                "termination_reason": "submitted" if submitted else "time_limit",
            }
        },
        ok=True,
        nodes=[
            vf.MessageNode(
                message=vf.UserMessage(content="task"),
                token_ids=[1],
                mask=[False],
                logprobs=[0],
                sampled=False,
            ),
            vf.MessageNode(
                message=vf.AssistantMessage(content="work"),
                token_ids=[2, 3],
                mask=[True, True],
                logprobs=[-0.1, -0.2],
                sampled=True,
                parent=0,
            ),
        ],
    )


def describe_submission_gated_scoring():
    @pytest.mark.parametrize("submitted", [False, True])
    async def it_only_verifies_a_passing_artifact_after_explicit_submission(monkeypatch, submitted):
        selected = task()
        trace = trace_for(selected, submitted)
        calls = []

        async def stage(runtime):
            calls.append("stage")

        async def passing(runtime, trace):
            calls.append("verify")
            return 1.0

        monkeypatch.setattr(selected, "stage_tests", stage)
        monkeypatch.setattr(selected, "run_verifier", passing)
        monkeypatch.setattr(
            "verifiers.v1.tasksets.harbor.taskset.collect", AsyncMock(return_value={})
        )
        await selected.finalize(trace, SimpleNamespace())
        await selected.score(trace, SimpleNamespace())
        assert trace.reward == float(submitted)
        assert calls == (["stage", "verify"] if submitted else [])

    async def it_verifies_and_keeps_partial_credit_for_an_unsubmitted_episode_when_evaluating(
        monkeypatch,
    ):
        from terminal_agents_rl.verifiers_taskset_v2 import taskset_class

        cls = taskset_class()
        selected = next(cls(cls.Config(suite="dev", score_unsubmitted=True)).load())
        trace = trace_for(selected, submitted=False)
        calls = []

        async def stage(runtime):
            calls.append("stage")

        async def partial(runtime, trace):
            calls.append("verify")
            return 0.5

        monkeypatch.setattr(selected, "stage_tests", stage)
        monkeypatch.setattr(selected, "run_verifier", partial)
        monkeypatch.setattr(
            "verifiers.v1.tasksets.harbor.taskset.collect", AsyncMock(return_value={})
        )
        await selected.finalize(trace, SimpleNamespace())
        await selected.score(trace, SimpleNamespace())
        assert selected.data.score_unsubmitted is True
        assert calls == ["stage", "verify"]
        assert trace.reward == 0.5

    async def it_verifies_an_auto_submitted_episode_without_the_evaluation_switch(monkeypatch):
        selected = task()
        trace = trace_for(selected)
        trace.info[INFO_KEY]["auto_submitted"] = True
        calls = []

        async def stage(runtime):
            calls.append("stage")

        async def passing(runtime, trace):
            calls.append("verify")
            return 1.0

        monkeypatch.setattr(selected, "stage_tests", stage)
        monkeypatch.setattr(selected, "run_verifier", passing)
        monkeypatch.setattr(
            "verifiers.v1.tasksets.harbor.taskset.collect", AsyncMock(return_value={})
        )
        await selected.finalize(trace, SimpleNamespace())
        await selected.score(trace, SimpleNamespace())
        assert selected.data.score_unsubmitted is False
        assert calls == ["stage", "verify"] and trace.reward == 1.0

    async def it_still_requires_harness_metadata_when_grading_unsubmitted_episodes():
        from terminal_agents_rl.verifiers_taskset_v2 import taskset_class

        cls = taskset_class()
        selected = next(cls(cls.Config(suite="dev", score_unsubmitted=True)).load())
        trace = trace_for(selected)
        trace.info.clear()
        with pytest.raises(vf.TaskError, match="Vanillux v2"):
            await selected.score(trace, SimpleNamespace())

    async def it_rejects_missing_harness_metadata(monkeypatch):
        selected = task()
        trace = trace_for(selected)
        trace.info.clear()
        with pytest.raises(vf.TaskError, match="Vanillux v2"):
            await selected.score(trace, SimpleNamespace())

    def it_loads_both_plugins_without_replacing_v1():
        from verifiers.v1.utils.loaders import harness_class, taskset_class

        old = harness_class("tarl-terminal")
        new = harness_class("tarl-vanillux-v2")
        assert old is not new
        assert "agent_budget_sec" not in old.Config.model_fields
        assert taskset_class("tarl-vanillux-v2")

    def it_rejects_an_emergency_deadline_that_can_preempt_the_local_budget():
        selected = task()
        trace = trace_for(selected)
        trace.agent.config.timeout.rollout = 1150
        with pytest.raises(vf.HarnessError, match="cleanup reserve"):
            v2.validate_pairing(BudgetConfig(), trace, selected.data)

    def it_rejects_a_v1_task_with_the_v2_harness():
        selected = task()
        with pytest.raises(vf.HarnessError, match="taskset"):
            v2.validate_pairing(BudgetConfig(), trace_for(selected), vf.TaskData(idx=0))


def describe_task_identity():
    def it_keys_a_task_by_name_wherever_the_tasks_are_checked_out(tmp_path):
        """A pool checkpoint written from one checkout resumes from another."""
        import shutil

        from terminal_agents_rl import suites
        from terminal_agents_rl.verifiers_taskset_v2 import taskset_class

        cls = taskset_class()
        keys = []
        for checkout in ("first", "second"):
            tree = shutil.copytree(suites.get("dev").root, tmp_path / checkout)
            tasks = list(cls(cls.Config(tasks_dir=str(tree))).load())
            keys.append([task.key for task in tasks])
        assert keys[0] == keys[1]
        assert keys[0] == [task.data.name for task in tasks]


def describe_rejected_turn_rendering():
    def it_is_off_by_default_so_training_keeps_sampled_tokens():
        assert v2.config_class()().rerender_rejected_turns is False

    def it_bridges_a_verbatim_rejected_turn_but_re_renders_one_whose_calls_were_renamed():
        from verifiers.v1.graph import prepare_turn
        from verifiers.v1.types import AssistantMessage, ToolCall, ToolMessage

        call = ToolCall(id="call_0", name="bash", arguments="{}")
        trace = trace_for(task())
        user = trace.nodes[0].message
        sampled = AssistantMessage(content="work", tool_calls=[call])
        trace.nodes[1].message = sampled

        def feedback(call_id):
            return ToolMessage(tool_call_id=call_id, content="Format error")

        verbatim = prepare_turn(trace, [user, sampled, feedback("call_0")])
        assert verbatim.previous_token_ids() == ([1], [2, 3])

        # The id the harness sends back after rejecting this call.
        wire = {"role": "assistant", "tool_calls": [{"id": "call_0", "type": "function"}]}
        v2.rename_rejected_calls(wire)
        renamed_id = wire["tool_calls"][0]["id"]
        renamed = AssistantMessage(
            content="work", tool_calls=[call.model_copy(update={"id": renamed_id})]
        )
        rerendered = prepare_turn(trace, [user, renamed, feedback(renamed_id)])
        assert rerendered.previous_token_ids() is None
        assert [message.role for message in rerendered.tail] == ["assistant", "tool"]


def describe_budget_zero_training():
    @pytest.mark.parametrize("rewards", [[1.0, 0.0], [0.0, 0.0]])
    async def it_preserves_sampled_tokens_and_applies_the_existing_advantage_gate(rewards):
        from prime_rl.configs.algorithm import GRPOAlgoConfig
        from prime_rl.orchestrator.algo.base import iter_trainable_traces
        from prime_rl.orchestrator.algo.grpo import GRPOAlgorithm
        from prime_rl.orchestrator.algo.routing import is_trainable
        from prime_rl.orchestrator.trajectories import trace_to_samples

        episodes = []
        for reward in rewards:
            trace = trace_for(task(), bool(reward))
            trace.record_reward("solved", reward)
            episodes.append(
                vf.Episode(
                    env=vf.EnvInfo(id="test", name="test"),
                    task=trace.task,
                    traces=[trace],
                    group=vf.GroupInfo(id="g"),
                )
            )
        assert len(list(iter_trainable_traces(episodes))) == 2
        await GRPOAlgorithm(GRPOAlgoConfig(), clients=None).score_group(episodes)
        for episode, reward in zip(episodes, rewards):
            trace = episode.traces[0]
            expected = reward - sum(rewards) / len(rewards)
            assert is_trainable(trace) == (expected != 0)
            sample = trace_to_samples(trace)[0]
            assert sample.token_ids == [1, 2, 3]
            assert sample.mask == [False, True, True]
            assert sample.logprobs == [0, -0.1, -0.2]
            assert trace.nodes[-1].advantages == [expected, expected]


def describe_the_framework_lifecycle():
    async def it_keeps_broker_failures_structured_and_chains_the_original_cause():
        error = RuntimeError("broker refused the request")
        runtime = v2.CommandRuntime(SimpleNamespace(run=AsyncMock(side_effect=error)))
        with pytest.raises(vf.SandboxError) as caught:
            await v2.bash(Budget(BudgetConfig()), runtime, "true", 1)
        assert caught.value.__cause__ is error

    @pytest.mark.parametrize("failure", [None, "context", "provider", "hard_timeout"])
    async def it_distinguishes_local_expiry_from_infrastructure_and_the_emergency_backstop(
        monkeypatch, failure
    ):
        from verifiers.v1.rollout import Rollout, RolloutTimeouts
        from verifiers.v1.runtimes import SubprocessConfig
        from verifiers.v1.session import RolloutLimits

        selected = task()
        cls = v2.harness_class()
        harness = cls(cls.Config(max_steps=1))
        runtime = SimpleNamespace(stopped=False)
        client = SimpleNamespace(close=AsyncMock())
        client.with_options = lambda **kwargs: client

        async def create(**kwargs):
            if failure == "provider":
                raise vf.ProviderError("explicit provider failure")
            await asyncio.Event().wait()

        client.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
        monkeypatch.setattr(v2.verifiers_harness, "_client", lambda *args: client)
        if failure == "context":
            from terminal_agents_rl.vanillux_v2_context import ContextGuard

            guard = ContextGuard(
                BudgetConfig(context_window_tokens=65536), AsyncMock(return_value=65536)
            )
            monkeypatch.setattr(v2, "context_guard", lambda *_, **__: guard)

        def almost_spent(config):
            budget = Budget(config)
            budget.started -= config.agent_budget_sec - 0.02
            return budget

        if failure not in {"hard_timeout", "context"}:
            monkeypatch.setattr(v2, "Budget", almost_spent)
        rollout = Rollout(
            task=selected,
            agent_config=trace_for(selected).agent.config,
            harness=harness,
            ctx=SimpleNamespace(model="policy", sampling=SimpleNamespace(as_kwargs=dict)),
            runtime_config=SubprocessConfig(),
            runtime=runtime,
            timeouts=RolloutTimeouts(agent=0.05 if failure == "hard_timeout" else 1200),
            limits=RolloutLimits(),
        )
        # Start at the agent stage; provisioning is exercised by the broker tests.
        rollout._opened = True
        rollout.trace.nodes = trace_for(selected).nodes
        rollout._harness_session = await harness.session(
            rollout.ctx, rollout.trace, runtime, "http://fake", "unused", {}, selected.data
        )
        await rollout.step()
        trace = await rollout.close()
        assert trace.is_completed and trace.ok == (failure in {None, "context"})
        assert trace.reward == 0
        assert trace.info[INFO_KEY]["submitted"] is False
        assert client.close.await_count == 1
        if failure in {None, "context"}:
            expected = "context_limit" if failure == "context" else "time_limit"
            assert trace.info[INFO_KEY]["termination_reason"] == expected
            assert not trace.errors and trace.rewards["solved"].score == 0
        else:
            assert trace.last_error.type == (
                "ProviderError" if failure == "provider" else "HarnessError"
            )

    async def it_grades_an_auto_submitted_time_limit_through_the_real_rollout(monkeypatch):
        from verifiers.v1.rollout import Rollout, RolloutTimeouts
        from verifiers.v1.runtimes import SubprocessConfig
        from verifiers.v1.session import RolloutLimits

        selected = task()
        cls = v2.harness_class()
        harness = cls(cls.Config(max_steps=1, auto_submit=True))
        client = SimpleNamespace(close=AsyncMock())
        client.with_options = lambda **kwargs: client

        async def create(**kwargs):
            await asyncio.Event().wait()

        client.chat = SimpleNamespace(completions=SimpleNamespace(create=create))
        monkeypatch.setattr(v2.verifiers_harness, "_client", lambda *args: client)

        def almost_spent(config):
            budget = Budget(config)
            budget.started -= config.agent_budget_sec - 0.02
            return budget

        monkeypatch.setattr(v2, "Budget", almost_spent)
        calls = []

        async def stage(runtime):
            calls.append("stage")

        async def passing(runtime, trace):
            calls.append("verify")
            return 1.0

        monkeypatch.setattr(selected, "stage_tests", stage)
        monkeypatch.setattr(selected, "run_verifier", passing)
        monkeypatch.setattr(
            "verifiers.v1.tasksets.harbor.taskset.collect", AsyncMock(return_value={})
        )
        runtime = SimpleNamespace(stopped=False)
        rollout = Rollout(
            task=selected,
            agent_config=trace_for(selected).agent.config,
            harness=harness,
            ctx=SimpleNamespace(model="policy", sampling=SimpleNamespace(as_kwargs=dict)),
            runtime_config=SubprocessConfig(),
            runtime=runtime,
            timeouts=RolloutTimeouts(agent=1200),
            limits=RolloutLimits(),
        )
        rollout._opened = True
        rollout.trace.nodes = trace_for(selected).nodes
        rollout._harness_session = await harness.session(
            rollout.ctx, rollout.trace, runtime, "http://fake", "unused", {}, selected.data
        )
        await rollout.step()
        trace = await rollout.close()
        outcome = trace.info[INFO_KEY]
        assert outcome["termination_reason"] == "time_limit"
        assert outcome["submitted"] is False and outcome["auto_submitted"] is True
        assert calls == ["stage", "verify"] and trace.reward == 1.0


@pytest.mark.broker
@pytest.mark.skipif(not broker.unix_socket_available(), reason="broker unavailable")
def describe_real_broker_timeouts():
    @pytest.mark.parametrize(
        "command,expected",
        [
            ("sleep 30", 124),
            # The intermediate sh can exit on TERM even when its descendant
            # ignores it; 124 does not certify that every descendant died.
            ("trap '' TERM; while :; do sleep 1; done", 124),
        ],
    )
    async def it_bounds_the_real_wrapper_and_allows_subsequent_commands_and_teardown(
        command, expected
    ):
        from terminal_agents_rl import verifiers_runtime

        cls = verifiers_runtime.runtime_class()
        runtime = cls(cls.Config(image="python:3.11-slim"), name=f"v2-test-{uuid4().hex[:10]}")
        harness_cls = v2.harness_class()
        harness = harness_cls(harness_cls.Config())
        await runtime.start()
        box_id = runtime._box().id
        try:
            await harness.setup(runtime)
            budget = Budget(BudgetConfig())
            started = time.monotonic()
            result = await v2.bash(budget, runtime, command, 1)
            assert f"exit_code={expected}" in result
            assert time.monotonic() - started < 20
            assert "alive" in await v2.bash(budget, runtime, "echo alive", 2)
            if "trap" in command:
                # Also keep the broker's direct child alive through TERM to
                # exercise the actual ten-second KILL grace on this deployment.
                started = time.monotonic()
                direct = await asyncio.to_thread(
                    runtime._box().process.exec, "trap '' TERM; exec sleep 30", timeout=1
                )
                assert direct.exit_code == 137
                assert 10 <= time.monotonic() - started < 20
        finally:
            await runtime.stop()
        with broker.sandbox_client() as client:
            assert box_id not in [box.id for box in client.list()]

    async def it_keeps_a_background_process_out_of_later_command_output():
        from terminal_agents_rl import verifiers_runtime

        cls = verifiers_runtime.runtime_class()
        runtime = cls(cls.Config(image="python:3.11-slim"), name=f"v2-test-{uuid4().hex[:10]}")
        harness_cls = v2.harness_class()
        harness = harness_cls(harness_cls.Config())
        await runtime.start()
        try:
            await harness.setup(runtime)
            budget = Budget(BudgetConfig())
            started = await v2.bash(
                budget,
                runtime,
                "(while :; do echo background-log-line; sleep 0.2; done) & echo started",
                10,
            )
            assert started.startswith("started")
            later = await v2.bash(budget, runtime, "sleep 1; echo hello", 10)
            assert later == "hello\n\n(exit_code=0)"
        finally:
            await runtime.stop()


def describe_command_output_limits():
    def _runtime(output):
        box = AsyncMock()
        box.run.return_value = SimpleNamespace(stdout=output, stderr="", exit_code=0)
        return box

    async def _seen(output, **limits):
        budget = Budget(BudgetConfig(**limits))
        return await v2.bash(budget, _runtime(output), "cat thing", 30)

    async def it_keeps_tmax_truncation_by_default():
        rendered = await _seen("x" * 12_000)
        assert rendered.startswith(vanillux.TOO_LONG_HINT)
        assert "---- HEAD (5000 chars) ----" in rendered

    async def it_caps_output_at_the_configured_size_and_says_how_to_read_the_rest():
        raw = "P6\n320 180\n255\n" + "\x15" * 12_000
        rendered = await _seen(raw, max_output_chars=4000)
        assert rendered.startswith(
            f"[Output truncated: {len(raw):,} characters; "
            "showing the first 2,000 and the last 2,000.]"
        )
        assert "xxd -s OFFSET -l LEN FILE" in rendered
        assert f"---- {len(raw) - 4000:,} characters omitted ----" in rendered
        assert rendered.endswith("\x15" * 2000 + "\n(exit_code=0)")
        assert len(rendered) < 5000

    async def it_leaves_output_within_the_cap_untouched():
        short = await _seen("hello\tworld\n", max_output_chars=4000)
        assert short == "hello\tworld\n\n(exit_code=0)"
