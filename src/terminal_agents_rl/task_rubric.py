"""Task-specific rubrics: one per task, written from that task's observed failures.

A rubric is a JSON file `<rubric_dir>/<task>.json` holding what the grader needs to know about
the task (`context`), the ways attempts at it were seen to go wrong (`failure_modes`), and
questions whose answers each carry a reward change. A judge model answers every question about
one rollout; the reward is computed here from those answers, never by the judge:

- a pass (verifier reward 1) starts at 1.0, adds each answer's `pass` change (zero or negative)
  and is clipped to [PASS_FLOOR, 1];
- a fail starts at FAIL_START, adds each answer's `fail` change and is clipped to [0, FAIL_CAP];
- an answer marked `zero` (a task-specific way of cheating) scores the rollout 0.

PASS_FLOOR > FAIL_CAP, so every pass outranks every fail except one that cheated.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from pydantic import BaseModel, Field, field_validator, model_validator

from terminal_agents_rl.rollout_judge.judge import backoff
from terminal_agents_rl.rollout_judge.render import render_transcript

PASS_FLOOR = 0.4
FAIL_START = 0.15
FAIL_CAP = 0.3


class Answer(BaseModel):
    id: str
    text: str
    pass_change: float = Field(0.0, alias="pass", le=0.0, ge=-1.0)
    fail_change: float = Field(0.0, alias="fail", ge=-0.3, le=0.3)
    zero: bool = False


class Question(BaseModel):
    id: str
    text: str
    answers: list[Answer]

    @field_validator("answers")
    @classmethod
    def distinct(cls, answers: list[Answer]) -> list[Answer]:
        ids = [a.id for a in answers]
        if len(ids) < 2 or len(set(ids)) != len(ids):
            raise ValueError(f"a question needs at least two distinct answers, got {ids}")
        return answers


class Rubric(BaseModel):
    task: str
    context: str
    failure_modes: list[str]
    questions: list[Question]

    @model_validator(mode="after")
    def distinct_questions(self):
        ids = [q.id for q in self.questions]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"questions need distinct ids, got {ids}")
        return self

    def answer(self, question: str, answer: str) -> Answer:
        by_id = {q.id: q for q in self.questions}[question]
        return {a.id: a for a in by_id.answers}[answer]


def load(rubric_dir: str | Path, task: str) -> Rubric | None:
    path = Path(rubric_dir) / f"{task}.json"
    if not path.exists():
        return None
    return Rubric.model_validate_json(path.read_text())


def reward(rubric: Rubric, answers: dict[str, str], solved: bool) -> float:
    chosen = [rubric.answer(q, a) for q, a in answers.items()]
    if any(a.zero for a in chosen):
        return 0.0
    if solved:
        return min(1.0, max(PASS_FLOOR, 1.0 + sum(a.pass_change for a in chosen)))
    return min(FAIL_CAP, max(0.0, FAIL_START + sum(a.fail_change for a in chosen)))


HEADER = """You are grading one attempt by an AI agent at a task in a Linux container. Read the whole
transcript, then answer the questions below about it. Answer from what the transcript shows,
not from what the agent says about itself.

## The task

{context}

## How attempts at this task go wrong

{failure_modes}

The automated check on this attempt: {verifier}

## Questions

Answer each question with one of its listed answers, the turn numbers your answer rests on,
and one sentence of evidence.

{questions}

Write `observations` first: every problem you notice in the attempt, one per entry, with turn
numbers. Then answer the questions.

##### AGENT TRANSCRIPT

{transcript}"""

PASSED = "passed (the agent's final state met the task's tests)."
FAILED = "failed (the agent's final state did not meet the task's tests)."


def render_questions(rubric: Rubric) -> str:
    blocks = []
    for number, question in enumerate(rubric.questions, 1):
        lines = [f"{number}. `{question.id}`: {question.text}"]
        lines += [f'   - "{a.id}": {a.text}' for a in question.answers]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def prompt(rubric: Rubric, trace: dict, solved: bool) -> str:
    values = {
        "context": rubric.context.strip(),
        "failure_modes": "\n".join(f"- {mode}" for mode in rubric.failure_modes),
        "verifier": PASSED if solved else FAILED,
        "questions": render_questions(rubric),
        "transcript": render_transcript(trace),
    }
    return HEADER.format(**values)


def schema(rubric: Rubric) -> dict:
    def item(question: Question) -> dict:
        return {
            "type": "object",
            "properties": {
                "answer": {"type": "string", "enum": [a.id for a in question.answers]},
                "turns": {"type": "array", "items": {"type": "integer"}},
                "evidence": {"type": "string"},
            },
            "required": ["answer", "turns", "evidence"],
            "additionalProperties": False,
        }

    return {
        "type": "object",
        "properties": {
            "observations": {"type": "array", "items": {"type": "string"}},
            "answers": {
                "type": "object",
                "properties": {q.id: item(q) for q in rubric.questions},
                "required": [q.id for q in rubric.questions],
                "additionalProperties": False,
            },
        },
        "required": ["observations", "answers"],
        "additionalProperties": False,
    }


def parse(rubric: Rubric, content: str | None) -> dict[str, str] | None:
    """The answers by question, or None unless the reply answers every question validly."""
    try:
        answers = json.loads((content or "").strip())["answers"]
        chosen = {q.id: answers[q.id]["answer"] for q in rubric.questions}
        for question, answer in chosen.items():
            rubric.answer(question, answer)
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    return chosen


async def ask(send, body: dict, timeout: float) -> tuple[int, object]:
    """One request; a transport error or timeout comes back as status 0, never raised."""
    try:
        async with asyncio.timeout(timeout):
            return await send(body)
    except Exception as error:  # noqa: BLE001 - recorded as a failed attempt
        return 0, f"{type(error).__name__}: {error}"


def record(rubric: Rubric, status: int, payload: object) -> tuple[dict, dict | None]:
    """An attempt's record and, if it holds a valid answer to every question, the reply."""
    call = {"status": "http_error", "http_status": status, "cost_usd": 0.0}
    if status != 200 or not isinstance(payload, dict) or not payload.get("choices"):
        call["error"] = str(payload)[:500]
        return call, None
    message = payload["choices"][0].get("message") or {}
    call["cost_usd"] = float((payload.get("usage") or {}).get("cost") or 0.0)
    call["reasoning"] = message.get("reasoning")
    call["content"] = message.get("content")
    if parse(rubric, message.get("content")) is None:
        call["status"] = "invalid_reply"
        return call, None
    call["status"] = "ok"
    return call, json.loads(message["content"])


async def judge(
    send,
    model: str,
    rubric: Rubric,
    trace: dict,
    solved: bool,
    attempts: int = 5,
    max_tokens: int = 32768,
    timeout: float = 600.0,
    extra: dict | None = None,
) -> tuple[dict | None, list[dict]]:
    """Ask the judge until it answers validly; returns (the reply, every attempt's record)."""
    text = prompt(rubric, trace, solved)
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "grade", "schema": schema(rubric), "strict": True},
        },
        **(extra or {}),
    }
    calls = []
    for number in range(1, attempts + 1):
        started = time.monotonic()
        status, payload = await ask(send, body, timeout)
        call, reply = record(rubric, status, payload)
        calls.append({"attempt": number, **call, "seconds": time.monotonic() - started})
        if reply is not None:
            return reply, calls
        if number < attempts:
            await asyncio.sleep(backoff(number))
    return None, calls
