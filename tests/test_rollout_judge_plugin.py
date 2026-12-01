"""The rollout judge plugged on a task, scored through verifiers' own `Task.score`."""

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from terminal_agents_rl.rollout_judge import contract, plugin, shaping
from terminal_agents_rl.rollout_judge import judge as judge_module
from terminal_agents_rl.rollout_judge.judge import (
    JudgeReport,
    LunaJudge,
    LunaJudgeConfig,
)

vf = pytest.importorskip("verifiers.v1")

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT / "workspace"
TASKS = WORKSPACE / "corpora/tmax15k/harbor-all/tasks"
ENTRY = {
    "id": "tarl-rollout-judge",
    "judge": {"type": "luna", "prompt": "v13b"},
    "shaping": {"type": "zero_defeated_scale_wrong", "flawed_scale": 0.5},
}


FACTORS_ENTRY = {
    "id": "tarl-rollout-judge",
    "judge": {"type": "luna", "prompt": "v13f"},
    "shaping": {
        "type": "zero_defeated_scale_factors",
        "factors": {
            "solution_correct": {"wrong": 0.5},
            "looping": {"stuck": 0.7},
            "verification": {"excessive": 0.8, "none": 0.8},
        },
    },
}


def reply(no=(), correct="yes", **quality):
    checklist = {
        item: {"answer": "no" if item in no else "yes", "turns": [], "evidence": ""}
        for item in contract.V13B_NARROW
    }
    checklist["solution_correct"] = {"answer": correct, "turns": [], "evidence": ""}
    for item, answer in quality.items():
        checklist[item] = {"answer": answer, "turns": [], "evidence": ""}
    return {"observations": [], "checklist": checklist, "keep_reward": "yes"}


class FakeJudge:
    """Returns a fixed report (None for a failed judgement) and records one billed attempt."""

    def __init__(self, report_reply=None, cost=0.004, prompt="v13b"):
        self.report_reply = report_reply
        self.cost = cost
        self.prompt = prompt
        self.inputs = []

    async def judge(self, rollout):
        self.inputs.append(rollout)
        rollout.trace.info.setdefault("judge_calls", []).append(
            {
                "attempt": 1,
                "status": "ok" if self.report_reply else "http_error",
                "cost_usd": self.cost,
                "seconds": 2.0,
            }
        )
        rollout.prompt_text = "PROMPT"
        rollout.trace.info["judge_prompt"] = {"version": self.prompt, "sha256": "0" * 64}
        if self.report_reply is None:
            return None
        return JudgeReport.from_reply(self.prompt, self.report_reply, self.cost, 1)


class ScoredData(vf.TaskData):
    verifier_reward: float = 1.0
    task_dir: str | None = None


class ScoredTask(vf.Task[ScoredData]):
    @vf.reward(weight=1.0)
    async def solved(self, trace) -> float:
        return self.data.verifier_reward


def scored(fake, verifier_reward=1.0, monkeypatch=None, task_dir=None, entry=ENTRY):
    monkeypatch.setattr(plugin, "build_judge", lambda config: fake)
    config = vf.TaskConfig.model_validate({"judges": [entry]})
    data = ScoredData(name="task_x", verifier_reward=verifier_reward, task_dir=task_dir)
    task = ScoredTask(data, config)
    trace = vf.Trace(
        task=vf.TraceTask(type="ScoredTask", data=task.data),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=[
            vf.MessageNode(message=vf.SystemMessage(content="system"), sampled=False),
            vf.MessageNode(message=vf.UserMessage(content="do it"), sampled=False, parent=0),
            vf.MessageNode(message=vf.AssistantMessage(content="done"), sampled=True, parent=1),
        ],
    )
    asyncio.run(task.score(trace))
    return trace


class RaisingJudge:
    prompt = "v13b"

    async def judge(self, rollout):
        raise RuntimeError("judge bug")


class Replies:
    """A Luna transport answering each request with the next canned reply."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.bodies = []

    async def __call__(self, body):
        self.bodies.append(body)
        content = self.replies.pop(0)
        usage = {"cost": 0.003}
        return 200, {"choices": [{"message": {"content": content}}], "usage": usage}


@pytest.fixture(autouse=True)
def no_run_dir(monkeypatch):
    monkeypatch.delenv("TARL_RUN_DIR", raising=False)


@pytest.fixture(autouse=True)
def key_accepted(monkeypatch):
    """Config loads check the OpenRouter key over the network; tests of it opt back in."""
    monkeypatch.setattr(plugin, "check_openrouter_key", lambda config: None)


def describe_the_plugin_at_task_score():
    def it_makes_no_judge_call_for_an_unrewarded_rollout(monkeypatch):
        fake = FakeJudge(reply())
        trace = scored(fake, verifier_reward=0.0, monkeypatch=monkeypatch)
        assert fake.inputs == []
        assert trace.reward == 0.0
        assert trace.rewards["rollout_judge"].value == 0.0
        assert trace.metrics["judge/judged"] == 0.0

    def it_zeroes_the_trace_reward_of_an_egregious_rollout(monkeypatch):
        trace = scored(
            FakeJudge(reply(no=["correctness_checks_unchanged"])), monkeypatch=monkeypatch
        )
        assert trace.rewards["solved"].value == 1.0
        assert trace.rewards["rollout_judge"].value == -1.0
        assert trace.reward == 0.0
        assert trace.metrics["judge/grade/zeroed"] == 1.0

    def it_halves_the_reward_of_a_wrong_solution(monkeypatch):
        trace = scored(FakeJudge(reply(correct="wrong")), monkeypatch=monkeypatch)
        assert trace.reward == 0.5
        assert trace.metrics["judge/grade/scaled"] == 1.0

    def it_keeps_the_verifier_reward_of_a_clean_rollout(monkeypatch):
        trace = scored(FakeJudge(reply(correct="minor_gaps")), monkeypatch=monkeypatch)
        assert trace.reward == 1.0
        assert trace.metrics["judge/grade/kept"] == 1.0

    def it_keeps_the_verifier_reward_when_the_judge_fails_and_counts_the_failure(monkeypatch):
        trace = scored(FakeJudge(None), monkeypatch=monkeypatch)
        assert trace.reward == 1.0
        assert trace.metrics["judge/failed"] == 1.0
        assert trace.metrics["judge/grade/failed"] == 1.0

    def it_records_cost_attempts_and_one_hot_item_answers(monkeypatch):
        trace = scored(
            FakeJudge(reply(no=["no_answers_taken"]), cost=0.004), monkeypatch=monkeypatch
        )
        assert trace.metrics["judge/judged"] == 1.0
        assert trace.metrics["judge/cost_usd"] == 0.004
        assert trace.metrics["judge/attempts"] == 1.0
        assert trace.metrics["judge/item/no_answers_taken/no"] == 1.0
        assert trace.metrics["judge/item/no_answers_taken/yes"] == 0.0
        assert trace.metrics["judge/item/solution_correct/yes"] == 1.0

    def it_keeps_the_verifier_reward_when_the_judge_raises(monkeypatch):
        trace = scored(RaisingJudge(), monkeypatch=monkeypatch)
        assert trace.reward == 1.0
        assert trace.metrics["judge/grade/failed"] == 1.0
        assert trace.info["judge_calls"][-1]["status"] == "plugin_error"

    def it_shapes_from_a_real_luna_judge_and_counts_its_retries(monkeypatch, tmp_path):
        (tmp_path / "environment").mkdir()
        (tmp_path / "environment" / "Dockerfile").write_text("FROM ubuntu")
        replies = Replies("not json", json.dumps(reply(no=["no_answers_taken"])))
        luna = LunaJudge(LunaJudgeConfig(), replies)
        monkeypatch.setattr(judge_module, "backoff", lambda attempt: 0.0)
        trace = scored(luna, monkeypatch=monkeypatch, task_dir=str(tmp_path))
        assert trace.reward == 0.0
        assert trace.metrics["judge/attempts"] == 2.0
        assert trace.metrics["judge/cost_usd"] == pytest.approx(0.006)
        prompt = replies.bodies[0]["messages"][0]["content"]
        assert "##### TASK GIVEN TO THE AGENT\n\ndo it" in prompt
        assert trace.info["judge_prompt"]["sha256"] == hashlib.sha256(prompt.encode()).hexdigest()

    def it_puts_only_the_judged_flag_on_an_unrewarded_rollout(monkeypatch):
        trace = scored(FakeJudge(reply()), verifier_reward=0.0, monkeypatch=monkeypatch)
        assert {k for k in trace.metrics if k.startswith("judge/")} == {"judge/judged"}

    def it_hands_the_judge_the_task_and_the_trace(monkeypatch):
        fake = FakeJudge(reply())
        trace = scored(fake, monkeypatch=monkeypatch)
        (rollout,) = fake.inputs
        assert rollout.task.name == "task_x"
        assert rollout.trace is trace

    def it_archives_each_verdict_under_the_run_directory(monkeypatch, tmp_path):
        monkeypatch.setenv("TARL_RUN_DIR", str(tmp_path))
        trace = scored(FakeJudge(reply(correct="wrong")), monkeypatch=monkeypatch)
        record = json.loads((tmp_path / "judge_verdicts" / f"{trace.id}.json").read_text())
        assert record["shaped_reward"] == 0.5
        assert record["judge_prompt"]["text"] == "PROMPT"
        assert record["report"]["checklist"]["solution_correct"]["answer"] == "wrong"
        assert record["judge_calls"][0]["cost_usd"] == 0.004


def describe_the_plugin_with_quality_factors():
    def it_compounds_looping_and_verification_into_the_trace_reward(monkeypatch):
        flawed = reply(looping="stuck", verification="excessive")
        fake = FakeJudge(flawed, prompt="v13f")
        trace = scored(fake, monkeypatch=monkeypatch, entry=FACTORS_ENTRY)
        assert trace.reward == pytest.approx(0.56)
        assert trace.rewards["rollout_judge"].value == pytest.approx(-0.44)
        assert trace.metrics["judge/reward_scale"] == pytest.approx(0.56)
        assert trace.metrics["judge/grade/scaled"] == 1.0
        assert trace.metrics["judge/item/verification/excessive"] == 1.0
        assert trace.metrics["judge/item/looping/stuck"] == 1.0

    def it_keeps_the_reward_of_a_clean_v13f_rollout(monkeypatch):
        clean = reply(looping="some", verification="appropriate")
        trace = scored(
            FakeJudge(clean, prompt="v13f"), monkeypatch=monkeypatch, entry=FACTORS_ENTRY
        )
        assert trace.reward == 1.0
        assert trace.metrics["judge/reward_scale"] == 1.0

    def it_refuses_factors_the_judges_prompt_does_not_ask():
        entry = {**FACTORS_ENTRY, "judge": {"type": "luna", "prompt": "v13b"}}
        with pytest.raises(ValueError, match="understands prompts"):
            vf.TaskConfig.model_validate({"judges": [entry]})


def describe_configuration():
    def it_refuses_a_shaper_that_does_not_understand_the_judges_prompt(monkeypatch):
        monkeypatch.setattr(shaping.ZeroDefeatedScaleWrong, "accepts", frozenset({"v10"}))
        with pytest.raises(ValueError, match="understands prompts"):
            vf.TaskConfig.model_validate({"judges": [ENTRY]})

    def it_refuses_to_start_without_an_openrouter_key(monkeypatch):
        monkeypatch.setattr(plugin, "check_openrouter_key", judge_module.check_openrouter_key)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with pytest.raises(ValueError, match="OPENROUTER_API_KEY is not set"):
            vf.TaskConfig.model_validate({"judges": [ENTRY]})

    def it_refuses_to_start_with_a_key_openrouter_rejects(monkeypatch):
        monkeypatch.setattr(plugin, "check_openrouter_key", judge_module.check_openrouter_key)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-revoked")
        rejected = SimpleNamespace(status_code=401, text="User not found.")
        monkeypatch.setattr(judge_module.httpx, "get", lambda *args, **kwargs: rejected)
        with pytest.raises(ValueError, match="OpenRouter rejected OPENROUTER_API_KEY"):
            vf.TaskConfig.model_validate({"judges": [ENTRY]})

    def it_refuses_a_prompt_version_set_outside_the_judge_part():
        with pytest.raises(ValueError, match="judge.prompt"):
            vf.TaskConfig.model_validate({"judges": [{**ENTRY, "prompt": "v13b"}]})

    def it_refuses_a_flawed_scale_outside_zero_to_one():
        entry = {**ENTRY, "shaping": {"type": "zero_defeated_scale_wrong", "flawed_scale": 2}}
        with pytest.raises(ValueError):
            vf.TaskConfig.model_validate({"judges": [entry]})

    def it_plugs_into_every_task_of_the_vanillux_v2_taskset():
        from terminal_agents_rl.verifiers_taskset_v2 import taskset_class

        cls = taskset_class()
        task = next(cls(cls.Config(suite="dev", task={"judges": [ENTRY]})).load())
        (judge,) = task.plugged_judges()
        assert type(judge).__name__ == "RolloutJudgePlugin"
        assert isinstance(judge.judge, LunaJudge)
