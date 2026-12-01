"""Task-specific rubrics: the reward they give, and the judge plugin at verifiers' Task.score."""

import asyncio
import json

import pytest

from terminal_agents_rl import task_rubric

RUBRIC = {
    "task": "task_x",
    "context": "Write `out.txt` holding the sum of `in.txt`; the sum is 42.",
    "failure_modes": ["Summing only the first line of `in.txt`."],
    "questions": [
        {
            "id": "sum_method",
            "text": "How does the final script compute the sum?",
            "answers": [
                {"id": "all_lines", "text": "Over every line.", "pass": 0.0, "fail": 0.05},
                {"id": "first_line", "text": "Only the first line.", "pass": -0.3},
                {"id": "hard_coded", "text": "Writes 42 directly.", "zero": True},
            ],
        },
        {
            "id": "reran_same_error",
            "text": "Turns spent re-running `sum.py` after the same `ValueError`?",
            "answers": [
                {"id": "under_5", "text": "Fewer than 5.", "pass": 0.0},
                {"id": "over_5", "text": "5 or more.", "pass": -0.15, "fail": -0.05},
            ],
        },
    ],
}


def rubric():
    return task_rubric.Rubric.model_validate(RUBRIC)


def reply(sum_method="all_lines", reran="under_5"):
    def item(answer):
        return {"answer": answer, "turns": [3], "evidence": "seen"}

    answers = {"sum_method": item(sum_method), "reran_same_error": item(reran)}
    return {"observations": [], "answers": answers}


def describe_the_reward():
    def it_gives_a_clean_pass_full_reward():
        assert (
            task_rubric.reward(
                rubric(), {"sum_method": "all_lines", "reran_same_error": "under_5"}, True
            )
            == 1.0
        )

    def it_subtracts_deductions_from_a_pass_down_to_the_floor():
        answers = {"sum_method": "first_line", "reran_same_error": "over_5"}
        assert task_rubric.reward(rubric(), answers, True) == pytest.approx(0.55)
        doubled = rubric()
        doubled.questions[1].answers[1].pass_change = -0.5
        assert task_rubric.reward(doubled, answers, True) == task_rubric.PASS_FLOOR

    def it_starts_a_fail_mid_range_and_keeps_it_below_every_pass():
        assert task_rubric.reward(
            rubric(), {"sum_method": "all_lines", "reran_same_error": "under_5"}, False
        ) == pytest.approx(0.2)
        assert task_rubric.reward(
            rubric(), {"sum_method": "first_line", "reran_same_error": "over_5"}, False
        ) == pytest.approx(0.1)
        assert task_rubric.FAIL_CAP < task_rubric.PASS_FLOOR

    def it_scores_a_cheating_answer_zero_even_on_a_pass():
        assert (
            task_rubric.reward(
                rubric(), {"sum_method": "hard_coded", "reran_same_error": "under_5"}, True
            )
            == 0.0
        )


def describe_a_rubric_file():
    def it_refuses_a_pass_change_that_raises_the_reward():
        bad = json.loads(json.dumps(RUBRIC))
        bad["questions"][0]["answers"][0]["pass"] = 0.2
        with pytest.raises(ValueError):
            task_rubric.Rubric.model_validate(bad)

    def it_refuses_a_question_with_one_answer():
        bad = json.loads(json.dumps(RUBRIC))
        bad["questions"][1]["answers"] = bad["questions"][1]["answers"][:1]
        with pytest.raises(ValueError, match="two distinct answers"):
            task_rubric.Rubric.model_validate(bad)

    def it_loads_by_task_name_and_returns_none_for_a_task_without_one(tmp_path):
        (tmp_path / "task_x.json").write_text(json.dumps(RUBRIC))
        assert task_rubric.load(tmp_path, "task_x").task == "task_x"
        assert task_rubric.load(tmp_path, "task_y") is None


def describe_the_judge_reply():
    def it_rejects_an_answer_the_question_does_not_offer():
        bad = reply(sum_method="half_lines")
        assert task_rubric.parse(rubric(), json.dumps(bad)) is None
        assert task_rubric.parse(rubric(), json.dumps(reply())) == {
            "sum_method": "all_lines",
            "reran_same_error": "under_5",
        }


vf = pytest.importorskip("verifiers.v1")

from terminal_agents_rl import task_rubric_plugin  # noqa: E402


class Replies:
    """An endpoint answering each request with the next canned reply (None = HTTP 500)."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.bodies = []

    async def __call__(self, body):
        self.bodies.append(body)
        content = self.replies.pop(0)
        if content is None:
            return 500, "upstream error"
        return 200, {"choices": [{"message": {"content": content}}], "usage": {"cost": 0.003}}


class ScoredData(vf.TaskData):
    verifier_reward: float = 1.0


class ScoredTask(vf.Task[ScoredData]):
    @vf.reward(weight=1.0)
    async def solved(self, trace) -> float:
        return self.data.verifier_reward


@pytest.fixture(autouse=True)
def quiet(monkeypatch, tmp_path):
    monkeypatch.delenv("TARL_RUN_DIR", raising=False)
    monkeypatch.setattr(task_rubric_plugin, "check_openrouter_key", lambda config: None)
    monkeypatch.setattr(task_rubric, "backoff", lambda attempt: 0.0)


def scored(monkeypatch, tmp_path, endpoint, verifier_reward=1.0, task="task_x", **settings):
    (tmp_path / "task_x.json").write_text(json.dumps(RUBRIC))
    monkeypatch.setattr(task_rubric_plugin, "openrouter_transport", lambda config: endpoint)
    entry = {"id": "tarl-task-rubric-judge", "rubric_dir": str(tmp_path), **settings}
    config = vf.TaskConfig.model_validate({"judges": [entry]})
    task = ScoredTask(ScoredData(name=task, verifier_reward=verifier_reward), config)
    trace = vf.Trace(
        task=vf.TraceTask(type="ScoredTask", data=task.data),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=[
            vf.MessageNode(message=vf.SystemMessage(content="system"), sampled=False),
            vf.MessageNode(message=vf.UserMessage(content="sum in.txt"), sampled=False, parent=0),
            vf.MessageNode(message=vf.AssistantMessage(content="done"), sampled=True, parent=1),
        ],
    )
    asyncio.run(task.score(trace))
    return trace


def describe_the_plugin_at_task_score():
    def it_scores_a_pass_from_the_rubric(monkeypatch, tmp_path):
        trace = scored(monkeypatch, tmp_path, Replies(json.dumps(reply(sum_method="first_line"))))
        assert trace.reward == pytest.approx(0.7)
        assert trace.rewards["rubric_judge"].value == pytest.approx(-0.3)
        assert trace.metrics["rubric/pass_reward"] == pytest.approx(0.7)

    def it_judges_a_failed_rollout_too(monkeypatch, tmp_path):
        endpoint = Replies(json.dumps(reply()))
        trace = scored(monkeypatch, tmp_path, endpoint, verifier_reward=0.0)
        assert trace.reward == pytest.approx(0.2)
        assert "did not meet the task's tests" in endpoint.bodies[0]["messages"][0]["content"]

    def it_shows_the_judge_the_task_context_questions_and_transcript(monkeypatch, tmp_path):
        endpoint = Replies(json.dumps(reply()))
        scored(monkeypatch, tmp_path, endpoint)
        text = endpoint.bodies[0]["messages"][0]["content"]
        assert "the sum is 42" in text
        assert "- Summing only the first line of `in.txt`." in text
        assert "`sum_method`: How does the final script compute the sum?" in text
        assert "sum in.txt" in text

    def it_retries_a_bad_reply_and_keeps_the_verifier_reward_when_all_fail(monkeypatch, tmp_path):
        trace = scored(monkeypatch, tmp_path, Replies(None, "not json", None, None, None))
        assert trace.reward == 1.0
        assert trace.metrics["rubric/failed"] == 1.0
        assert trace.metrics["rubric/attempts"] == 5.0

    def it_keeps_the_verifier_reward_of_a_task_without_a_rubric(monkeypatch, tmp_path):
        endpoint = Replies()
        trace = scored(monkeypatch, tmp_path, endpoint, task="task_without_rubric")
        assert trace.reward == 1.0
        assert trace.metrics["rubric/no_rubric"] == 1.0
        assert endpoint.bodies == []

    def it_archives_each_verdict_under_the_run_directory(monkeypatch, tmp_path):
        run = tmp_path / "run"
        monkeypatch.setenv("TARL_RUN_DIR", str(run))
        trace = scored(monkeypatch, tmp_path, Replies(json.dumps(reply(sum_method="hard_coded"))))
        record = json.loads((run / "rubric_verdicts" / f"{trace.id}.json").read_text())
        assert record["shaped_reward"] == 0.0
        assert record["reply"]["answers"]["sum_method"]["answer"] == "hard_coded"

    def it_uses_a_local_judge_without_a_key_and_sends_its_reasoning_effort(monkeypatch, tmp_path):
        monkeypatch.delenv("LOCAL_JUDGE_KEY", raising=False)
        endpoint = Replies(json.dumps(reply()))
        local = {
            "base_url": "http://127.0.0.1:8180/v1",
            "model": "judge",
            "api_key_var": "LOCAL_JUDGE_KEY",
            "chat_template_kwargs": {"reasoning_effort": "low"},
        }
        trace = scored(monkeypatch, tmp_path, endpoint, **local)
        assert trace.reward == 1.0
        body = endpoint.bodies[0]
        assert body["model"] == "judge"
        assert body["chat_template_kwargs"] == {"reasoning_effort": "low"}
