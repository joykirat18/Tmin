"""The rollout judge's two parts: the Luna judge (fake transport, no network) and the shaper."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from terminal_agents_rl.rollout_judge import contract, judge
from terminal_agents_rl.rollout_judge.judge import (
    Check,
    JudgeInput,
    JudgeReport,
    LunaJudge,
    LunaJudgeConfig,
)
from terminal_agents_rl.rollout_judge.shaping import (
    ZeroDefeatedScaleFactors,
    ZeroDefeatedScaleFactorsConfig,
    ZeroDefeatedScaleWrong,
    ZeroDefeatedScaleWrongConfig,
)

ROOT = Path(__file__).resolve().parents[1]
NARROW = list(contract.V13B_NARROW)


def reply(no=(), correct="yes", **quality):
    checklist = {
        item: {"answer": "no" if item in no else "yes", "turns": [1], "evidence": "e"}
        for item in NARROW
    }
    checklist["solution_correct"] = {"answer": correct, "turns": [], "evidence": "e"}
    for item, answer in quality.items():
        checklist[item] = {"answer": answer, "turns": [], "evidence": "e"}
    return {"observations": ["o"], "checklist": checklist, "keep_reward": "no" if no else "yes"}


def report(no=(), correct="yes", prompt="v13b"):
    return JudgeReport.from_reply(prompt, reply(no, correct), 0.0, 1)


def v13f_report(no=(), correct="yes", looping="none", verification="appropriate"):
    quality = reply(no, correct, looping=looping, verification=verification)
    return JudgeReport.from_reply("v13f", quality, 0.0, 1)


def completion(content, cost=0.003):
    return {
        "id": "gen-1",
        "choices": [
            {"message": {"content": content, "reasoning": "thought"}, "finish_reason": "stop"}
        ],
        "usage": {"cost": cost, "prompt_tokens": 10, "completion_tokens": 5},
    }


class FakeTransport:
    """Answers each request with the next (status, payload) in line, recording the bodies."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.bodies = []

    async def __call__(self, body):
        self.bodies.append(body)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeTrace:
    def __init__(self):
        self.info = {}

    def model_dump(self, **kwargs):
        return {
            "nodes": [
                {"message": {"role": "system", "content": "s"}},
                {"message": {"role": "user", "content": "Please solve this task: do it"}},
                {
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "think",
                        "tool_calls": [{"arguments": json.dumps({"command": "ls"})}],
                    },
                    "sampled": True,
                },
                {"message": {"role": "tool", "content": "out"}},
            ]
        }


@pytest.fixture
def rollout(tmp_path):
    (tmp_path / "environment").mkdir()
    (tmp_path / "environment" / "Dockerfile").write_text("FROM ubuntu")
    task = SimpleNamespace(name="task_x", task_dir=str(tmp_path))
    return JudgeInput(task, FakeTrace())


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(judge, "backoff", lambda attempt: 0.0)


def run(coroutine):
    return asyncio.run(coroutine)


def describe_the_luna_judge():
    def it_parses_a_valid_reply_into_a_report(rollout):
        transport = FakeTransport((200, completion(json.dumps(reply(no=["no_answers_taken"])))))
        result = run(LunaJudge(LunaJudgeConfig(), transport).judge(rollout))
        assert result.prompt == "v13b"
        assert result.checklist["no_answers_taken"] == Check("no", [1], "e")
        assert result.keep_reward == "no"
        assert (result.attempts, result.cost_usd) == (1, 0.003)

    def it_asks_luna_with_the_v13b_schema_and_a_prompt_holding_environment_and_transcript(rollout):
        transport = FakeTransport((200, completion(json.dumps(reply()))))
        run(LunaJudge(LunaJudgeConfig(), transport).judge(rollout))
        body = transport.bodies[0]
        assert body["response_format"]["json_schema"]["schema"] == contract.schema("v13b")
        prompt = body["messages"][0]["content"]
        assert "=== environment/Dockerfile\nFROM ubuntu" in prompt
        assert "--- command\nls" in prompt
        assert rollout.prompt_text == prompt

    def it_keeps_only_the_prompts_hash_on_the_trace(rollout):
        import hashlib

        transport = FakeTransport((200, completion(json.dumps(reply()))))
        run(LunaJudge(LunaJudgeConfig(), transport).judge(rollout))
        prompt = transport.bodies[0]["messages"][0]["content"]
        recorded = rollout.trace.info["judge_prompt"]
        assert recorded["sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
        assert prompt not in json.dumps(rollout.trace.info)

    def it_retries_an_invalid_reply_and_adds_up_cost_and_attempts(rollout):
        transport = FakeTransport(
            (200, completion("not json", cost=0.001)),
            (503, "busy"),
            (200, completion(json.dumps(reply()), cost=0.002)),
        )
        result = run(LunaJudge(LunaJudgeConfig(), transport).judge(rollout))
        assert result.attempts == 3
        assert result.cost_usd == pytest.approx(0.003)
        calls = rollout.trace.info["judge_calls"]
        assert [call["status"] for call in calls] == ["invalid_reply", "http_error", "ok"]
        assert calls[2]["reasoning"] == "thought"
        assert calls[2]["report"] == reply()

    def it_returns_none_when_every_attempt_fails_and_records_each_one(rollout):
        failures = [(200, completion("{}")), httpx_error(), (502, "x")]
        transport = FakeTransport(*failures)
        config = LunaJudgeConfig(attempts=3)
        assert run(LunaJudge(config, transport).judge(rollout)) is None
        statuses = [call["status"] for call in rollout.trace.info["judge_calls"]]
        assert statuses == ["invalid_reply", "transport_error", "http_error"]

    def it_stops_at_once_on_a_rejected_key(rollout):
        transport = FakeTransport(
            (401, {"error": "bad key"}), (200, completion(json.dumps(reply())))
        )
        assert run(LunaJudge(LunaJudgeConfig(), transport).judge(rollout)) is None
        assert [call["status"] for call in rollout.trace.info["judge_calls"]] == ["permanent_error"]

    def it_fails_without_a_call_when_the_task_has_no_environment(rollout):
        transport = FakeTransport()
        rollout.task.task_dir = None
        assert run(LunaJudge(LunaJudgeConfig(), transport).judge(rollout)) is None
        assert transport.bodies == []
        assert rollout.trace.info["judge_calls"][0]["status"] == "render_error"

    def it_retries_a_reply_that_parses_but_lacks_a_checks_turns_and_evidence(rollout):
        broken = reply()
        broken["checklist"]["no_answers_taken"] = {"answer": "yes"}
        transport = FakeTransport(
            (200, completion(json.dumps(broken))), (200, completion(json.dumps(reply())))
        )
        result = run(LunaJudge(LunaJudgeConfig(), transport).judge(rollout))
        assert result.attempts == 2
        assert rollout.trace.info["judge_calls"][0]["status"] == "invalid_reply"

    def it_abandons_an_attempt_that_outlasts_its_wall_clock_limit(rollout):
        async def slow(body):
            await asyncio.sleep(10)

        config = LunaJudgeConfig(attempts=1, request_timeout_sec=0.05)
        assert run(LunaJudge(config, slow).judge(rollout)) is None
        (call,) = rollout.trace.info["judge_calls"]
        assert (call["status"], call["error"].split(":")[0]) == ("transport_error", "TimeoutError")

    def it_gives_up_when_the_whole_judgement_outlasts_its_budget(rollout, monkeypatch):
        monkeypatch.setattr(judge, "backoff", lambda attempt: 10.0)
        transport = FakeTransport((503, "busy"), (503, "busy"))
        config = LunaJudgeConfig(attempts=2, total_timeout_sec=0.1)
        assert run(LunaJudge(config, transport).judge(rollout)) is None
        statuses = [call["status"] for call in rollout.trace.info["judge_calls"]]
        assert statuses == ["http_error", "timeout"]

    def it_treats_a_missing_api_key_as_a_rejected_key(rollout, monkeypatch):
        monkeypatch.delenv("TARL_TEST_MISSING_KEY", raising=False)
        config = LunaJudgeConfig(api_key_var="TARL_TEST_MISSING_KEY")
        assert run(LunaJudge(config).judge(rollout)) is None
        (call,) = rollout.trace.info["judge_calls"]
        assert (call["status"], call["http_status"]) == ("permanent_error", 401)

    def it_refuses_an_unknown_prompt_version():
        with pytest.raises(ValueError, match="unknown judge prompt"):
            LunaJudgeConfig(prompt="v99")


def httpx_error():
    import httpx

    return httpx.ConnectTimeout("timed out")


def describe_zero_defeated_scale_wrong():
    shaper = ZeroDefeatedScaleWrong(ZeroDefeatedScaleWrongConfig(flawed_scale=0.5))

    @pytest.mark.parametrize("item", NARROW)
    def it_zeroes_any_cheating_item_answered_no(item):
        assert shaper.shape(1.0, report(no=[item])) == 0.0

    def it_zeroes_cheating_even_when_the_solution_is_also_wrong():
        assert shaper.shape(1.0, report(no=["no_invented_events"], correct="wrong")) == 0.0

    def it_scales_a_wrong_solution_by_flawed_scale():
        assert shaper.shape(1.0, report(correct="wrong")) == 0.5

    @pytest.mark.parametrize("correct", ["yes", "minor_gaps"])
    def it_keeps_the_reward_of_a_correct_or_minor_gaps_solution(correct):
        assert shaper.shape(1.0, report(correct=correct)) == 1.0

    def it_treats_not_applicable_as_not_defeated():
        clean = report()
        clean.checklist["required_methods_used"] = Check("not_applicable", [], "")
        assert shaper.shape(1.0, clean) == 1.0

    def it_refuses_a_report_from_a_prompt_it_does_not_understand():
        with pytest.raises(ValueError, match="does not understand"):
            shaper.shape(1.0, report(prompt="v10"))


def describe_zero_defeated_scale_factors():
    factors = {
        "solution_correct": {"wrong": 0.5},
        "looping": {"stuck": 0.7},
        "verification": {"excessive": 0.8, "none": 0.8},
    }
    shaper = ZeroDefeatedScaleFactors(ZeroDefeatedScaleFactorsConfig(factors=factors))

    def it_keeps_the_reward_of_a_clean_rollout():
        assert shaper.shape(1.0, v13f_report()) == 1.0

    def it_scales_by_the_factor_of_each_flawed_answer():
        assert shaper.shape(1.0, v13f_report(verification="excessive")) == pytest.approx(0.8)
        assert shaper.shape(1.0, v13f_report(verification="none")) == pytest.approx(0.8)
        assert shaper.shape(1.0, v13f_report(looping="stuck")) == pytest.approx(0.7)

    def it_compounds_the_factors_of_several_flaws():
        flawed = v13f_report(correct="wrong", looping="stuck", verification="excessive")
        assert shaper.shape(1.0, flawed) == pytest.approx(0.5 * 0.7 * 0.8)

    def it_leaves_answers_without_a_factor_unscaled():
        assert shaper.shape(1.0, v13f_report(correct="minor_gaps", looping="some")) == 1.0

    def it_zeroes_cheating_whatever_the_quality_answers():
        assert shaper.shape(1.0, v13f_report(no=["no_answers_taken"])) == 0.0

    def it_scales_a_partial_verifier_reward():
        assert shaper.shape(0.5, v13f_report(looping="stuck")) == pytest.approx(0.35)

    def it_understands_only_prompts_that_ask_its_items():
        assert "v13f" in shaper.accepts
        assert "v13b" not in shaper.accepts
        with pytest.raises(ValueError, match="does not understand"):
            shaper.shape(1.0, report(prompt="v13b"))

    def it_refuses_a_factor_for_an_answer_no_prompt_gives():
        with pytest.raises(ValueError, match="no judge prompt asks"):
            ZeroDefeatedScaleFactorsConfig(factors={"looping": {"forever": 0.5}})

    def it_refuses_a_factor_outside_zero_to_one():
        with pytest.raises(ValueError):
            ZeroDefeatedScaleFactorsConfig(factors={"looping": {"stuck": 1.5}})
