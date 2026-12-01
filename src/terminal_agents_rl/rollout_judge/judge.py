"""Part 1 of the rollout judge: read a rollout, return a checklist report.

A judge knows nothing about rewards. It renders the rollout into its prompt, asks a model, and
returns a `JudgeReport`, or None when every attempt failed. Retries happen inside the judge,
and every attempt is recorded in `trace.info["judge_calls"]` with the model's reasoning, its
raw reply and the parsed report. The prompt text is left on the `JudgeInput` for the caller to
archive; the trace keeps only its version and hash (`trace.info["judge_prompt"]`), since the
trace already holds the transcript the prompt was rendered from.

`LunaJudge` is GPT-6 Luna on OpenRouter, asked the way the judge-calibration study's judge asked it: one user
message, a strict JSON schema, 32,768 output tokens.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import httpx
from pydantic import BaseModel, field_validator

from terminal_agents_rl.rollout_judge import contract
from terminal_agents_rl.rollout_judge.render import fill

if TYPE_CHECKING:
    from verifiers.v1.task import TaskData
    from verifiers.v1.trace import Trace

# HTTP statuses worth retrying; any other 4xx is a request retrying will not fix (bad key,
# prompt too long).
RETRYABLE = {408, 429, 500, 502, 503, 504}


@dataclass
class JudgeInput:
    task: TaskData
    """The task: its name and the directory holding its environment files."""
    trace: Trace
    """The transcript."""
    prompt_text: str | None = None
    """Filled in by the judge: the exact prompt it sent."""


@dataclass(frozen=True)
class Check:
    answer: str
    turns: list[int]
    evidence: str


@dataclass
class JudgeReport:
    prompt: str
    """The prompt version, e.g. "v13b"; it names the checklist's items and answers."""
    observations: list[str]
    checklist: dict[str, Check]
    keep_reward: str
    cost_usd: float
    """Summed over attempts, failed ones included."""
    attempts: int

    @classmethod
    def from_reply(cls, prompt: str, reply: dict, cost_usd: float, attempts: int) -> JudgeReport:
        return cls(
            prompt=prompt,
            observations=list(reply["observations"]),
            checklist={item: Check(**check) for item, check in reply["checklist"].items()},
            keep_reward=reply["keep_reward"],
            cost_usd=cost_usd,
            attempts=attempts,
        )

    def to_json(self) -> dict:
        return asdict(self)


class Judge(Protocol):
    prompt: str
    """The prompt version this judge's reports answer."""

    async def judge(self, rollout: JudgeInput) -> JudgeReport | None: ...


class LunaJudgeConfig(BaseModel):
    type: Literal["luna"] = "luna"
    prompt: str = "v13b"
    model: str = "openai/gpt-6-luna"
    base_url: str = "https://openrouter.ai/api/v1"
    api_key_var: str = "OPENROUTER_API_KEY"
    # the judge-calibration study's judge: 32,768 output tokens, 5 attempts.
    max_tokens: int = 32768
    attempts: int = 5
    request_timeout_sec: float = 300.0
    """Wall clock per attempt. Luna took 46 s at the median and 83 s at most on the judge-calibration study's
    v13b runs."""
    total_timeout_sec: float = 900.0
    """Wall clock for the whole judgement, retries and backoff included; the sandbox is held
    meanwhile. Running out counts as a failed judgement."""

    @field_validator("prompt")
    @classmethod
    def known_prompt(cls, prompt: str) -> str:
        contract.template(prompt)
        return prompt


_KEYS_CHECKED: set[tuple[str, str]] = set()


def check_openrouter_key(config: LunaJudgeConfig) -> None:
    """Refuse to start without a key OpenRouter accepts (asked once per process and key).

    A run whose judge cannot reach Luna must stop at startup with a clear message, not train on
    unjudged verifier rewards. A key that fails later, mid-run, is a failed judgement instead.
    """
    key = os.environ.get(config.api_key_var)
    if not key:
        raise ValueError(f"{config.api_key_var} is not set; the Luna judge needs an OpenRouter key")
    if (config.base_url, key) in _KEYS_CHECKED:
        return
    try:
        response = httpx.get(
            f"{config.base_url}/key", headers={"Authorization": f"Bearer {key}"}, timeout=30
        )
    except httpx.HTTPError as error:
        raise ValueError(f"could not check {config.api_key_var} with OpenRouter: {error}") from None
    if response.status_code != 200:
        raise ValueError(
            f"OpenRouter rejected {config.api_key_var} "
            f"(HTTP {response.status_code}: {response.text[:200]})"
        )
    _KEYS_CHECKED.add((config.base_url, key))


Transport = Callable[[dict], Awaitable[tuple[int, Any]]]
"""Sends a request body; returns the HTTP status and the parsed JSON (or the raw text)."""


def openrouter_transport(config: LunaJudgeConfig) -> Transport:
    async def send(body: dict) -> tuple[int, Any]:
        key = os.environ.get(config.api_key_var)
        if not key:
            return 401, f"{config.api_key_var} is not set"
        async with httpx.AsyncClient(timeout=config.request_timeout_sec) as client:
            response = await client.post(
                f"{config.base_url}/chat/completions",
                json=body,
                headers={"Authorization": f"Bearer {key}"},
            )
        try:
            return response.status_code, response.json()
        except json.JSONDecodeError:
            return response.status_code, response.text

    return send


def backoff(attempt: int) -> float:
    """the judge-calibration study's backoff: 4 s doubling, capped at 60 s, jittered by half either way."""
    return min(60.0, 4.0 * 2 ** (attempt - 1)) * random.uniform(0.5, 1.5)


def parse_report(content: str | None, prompt: str) -> dict | None:
    """The reply as a report dict, or None unless it parses and fits the prompt's checklist."""
    try:
        report = json.loads((content or "").strip())
    except json.JSONDecodeError:
        return None
    if not contract.valid(report, prompt):
        return None
    try:
        JudgeReport.from_reply(prompt, report, 0.0, 0)
    except (KeyError, TypeError, ValueError):
        return None
    return report


def _http_failure(status: int, payload: Any) -> dict | None:
    """A call record's status and error for a failed HTTP exchange, or None if it succeeded."""
    if status in RETRYABLE:
        return {"status": "http_error", "error": f"HTTP {status}: {str(payload)[:500]}"}
    if status >= 400:
        return {"status": "permanent_error", "error": f"HTTP {status}: {str(payload)[:500]}"}
    if not isinstance(payload, dict) or "error" in payload or not payload.get("choices"):
        return {"status": "http_error", "error": f"no choices: {str(payload)[:500]}"}
    return None


def _reply_record(payload: dict, prompt: str) -> dict:
    choice = payload["choices"][0]
    message = choice.get("message") or {}
    report = parse_report(message.get("content"), prompt)
    usage = payload.get("usage") or {}
    return {
        "status": "ok" if report is not None else "invalid_reply",
        "error": None if report is not None else "reply is not a valid report",
        "generation_id": payload.get("id"),
        "provider": payload.get("provider"),
        "finish_reason": choice.get("finish_reason"),
        "reasoning": message.get("reasoning_content") or message.get("reasoning"),
        "reasoning_details": message.get("reasoning_details"),
        "content": message.get("content"),
        "report": report,
        "usage": usage,
        "cost_usd": float(usage.get("cost") or 0.0),
    }


class LunaJudge:
    def __init__(self, config: LunaJudgeConfig, transport: Transport | None = None) -> None:
        self.config = config
        self.prompt = config.prompt
        self.template = contract.template(config.prompt)
        self.transport = transport or openrouter_transport(config)

    def render(self, rollout: JudgeInput) -> str:
        task_dir = getattr(rollout.task, "task_dir", None)
        if not task_dir:
            raise ValueError(f"task {rollout.task.name} has no task_dir to read its environment")
        trace = rollout.trace.model_dump(mode="json", include={"nodes"})
        return fill(self.template, trace, Path(task_dir))

    def body(self, prompt_text: str) -> dict:
        return {
            "model": self.config.model,
            "messages": [{"role": "user", "content": prompt_text}],
            "max_tokens": self.config.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "report",
                    "schema": contract.schema(self.config.prompt),
                    "strict": True,
                },
            },
        }

    async def attempt(self, body: dict, number: int) -> dict:
        """One request, recorded whatever happens; never raises except on cancellation."""
        started = time.monotonic()
        try:
            async with asyncio.timeout(self.config.request_timeout_sec):
                status, payload = await self.transport(body)
            record = _http_failure(status, payload) or _reply_record(payload, self.prompt)
            record["http_status"] = status
        except Exception as error:  # noqa: BLE001 - a failed attempt is recorded, not raised
            record = {"status": "transport_error", "error": f"{type(error).__name__}: {error}"}
        record.setdefault("cost_usd", 0.0)
        return {
            "name": "rollout_judge",
            "attempt": number,
            "model": self.config.model,
            "prompt": self.prompt,
            "seconds": time.monotonic() - started,
            **record,
        }

    async def judge(self, rollout: JudgeInput) -> JudgeReport | None:
        info = rollout.trace.info
        calls = info.setdefault("judge_calls", [])
        try:
            prompt_text = await asyncio.to_thread(self.render, rollout)
        except Exception as error:  # noqa: BLE001 - counted as a failed judgement
            calls.append(
                {
                    "name": "rollout_judge",
                    "attempt": 0,
                    "status": "render_error",
                    "error": f"{type(error).__name__}: {error}",
                    "cost_usd": 0.0,
                }
            )
            return None
        rollout.prompt_text = prompt_text
        info["judge_prompt"] = {
            "version": self.prompt,
            "sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
            "chars": len(prompt_text),
        }
        try:
            async with asyncio.timeout(self.config.total_timeout_sec):
                return await self._ask(self.body(prompt_text), calls)
        except TimeoutError:
            calls.append(
                {
                    "name": "rollout_judge",
                    "attempt": 0,
                    "status": "timeout",
                    "error": f"no report within {self.config.total_timeout_sec} s",
                    "cost_usd": 0.0,
                }
            )
            return None

    async def _ask(self, body: dict, calls: list[dict]) -> JudgeReport | None:
        cost = 0.0
        for number in range(1, self.config.attempts + 1):
            call = await self.attempt(body, number)
            calls.append(call)
            cost += call["cost_usd"]
            if call["status"] == "ok":
                return JudgeReport.from_reply(self.prompt, call["report"], cost, number)
            if call["status"] == "permanent_error":
                break
            if number < self.config.attempts:
                await asyncio.sleep(backoff(number))
        return None
