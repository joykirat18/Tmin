"""Vanillux's shared agent surface, bound to Harbor and a vLLM HTTP server.

Only the transport and episode accounting live here. Prompts, persistent shell,
submission and observation truncation come from the training harness.
"""

import asyncio
import hashlib
import json
import shlex
from pathlib import Path

import httpx
from harbor.agents.base import BaseAgent
from harbor.models.agent.context import AgentContext

from terminal_agents_rl import vanillux as v
from terminal_agents_rl.eval_config import AgentSettings


class ContextExhausted(Exception):
    """The rendered conversation has used the episode's context budget."""


async def post(client: httpx.AsyncClient, url: str, payload: dict) -> dict:
    """Retry transient transport/server failures, never invalid requests."""
    for attempt in range(4):
        try:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPStatusError, httpx.TransportError) as exc:
            if attempt == 3 or not _retryable(exc):
                raise
        await asyncio.sleep(2**attempt)
    raise AssertionError("unreachable")


def _retryable(exc) -> bool:
    return isinstance(exc, httpx.TransportError) or exc.response.status_code in {
        429,
        500,
        502,
        503,
        504,
    }


def command_from(message: dict) -> tuple[str, str]:
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        raise ValueError("Expected exactly one bash tool call.")
    call = calls[0]
    function = call.get("function", {})
    if function.get("name") != "bash":
        raise ValueError("Only the bash tool is available.")
    try:
        arguments = json.loads(function.get("arguments", ""))
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Tool arguments must be a JSON object.") from exc
    if not isinstance(arguments, dict) or not isinstance(arguments.get("command"), str):
        raise ValueError("The bash tool requires a string command.")
    return call["id"], arguments["command"]


def reject_turn(messages: list[dict], message: dict, error: str) -> None:
    """Balance every tool call, including malformed multiple-call responses."""
    feedback = v.FORMAT_ERROR_TEMPLATE.format(error=error)
    calls = message.get("tool_calls") or []
    if not calls:
        messages.append({"role": "user", "content": feedback})
    for call in calls:
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": feedback})


def is_submission(command: str) -> bool:
    try:
        return shlex.split(command) == ["echo", v.SUBMIT_MARKER]
    except ValueError:
        return False


class EvaluationAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "vanillux"

    def version(self) -> str:
        return "1.0"

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        api_base: str,
        settings: dict | None = None,
        seed: int = 42,
        **kwargs,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.settings = AgentSettings.model_validate(settings or {})
        self.api_base = api_base.rstrip("/")
        self.seed = seed
        self.messages: list[dict] = []
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}
        self.stop_reason = "error"
        self.steps = 0

    async def setup(self, environment) -> None:
        result = await environment.exec(
            f"printf %s {shlex.quote(v.WRAPPER_SOURCE)} > {v.WRAPPER}"
            f" && chmod +x {v.WRAPPER} && pwd > {v.CWD_FILE} && export -p > {v.ENV_FILE}",
            timeout_sec=30,
        )
        if result.return_code != 0:
            raise RuntimeError(f"Could not install the shell wrapper: {result.stderr}")

    async def run(self, instruction: str, environment, context: AgentContext) -> None:
        self.messages = [
            {"role": "system", "content": v.SYSTEM_PROMPT},
            {"role": "user", "content": v.instruction(instruction)},
        ]
        # Stable per-task seeds do not depend on Harbor's randomized trial ids/order.
        identity = f"{self.seed}\0{instruction}".encode()
        self.seed = int.from_bytes(hashlib.sha256(identity).digest()[:4], "big") % (2**31)
        try:
            async with httpx.AsyncClient(timeout=self.settings.request_timeout) as client:
                await self._episode(client, environment, context)
        except ContextExhausted:
            self.stop_reason = "context"
        except asyncio.CancelledError:
            self.stop_reason = "cancelled_or_timeout"
            raise
        except Exception:
            self.stop_reason = "error"
            raise
        finally:
            self._save(context)

    async def _episode(self, client, environment, context) -> None:
        self.stop_reason = "turns"
        for step in range(self.settings.max_steps):
            self.steps = step + 1
            response = await self._query(client)
            self._record_usage(response)
            message = response["choices"][0]["message"]
            self.messages.append(message)
            done = await self._act(message, environment)
            self._save(context)
            if done:
                self.stop_reason = "submitted"
                return

    async def _query(self, client) -> dict:
        payload = {
            "model": self.model_name,
            "messages": self.messages,
            "tools": [v.BASH_TOOL],
            "chat_template_kwargs": {"enable_thinking": self.settings.enable_thinking},
        }
        tokens = await post(client, f"{self.api_base}/tokenize", payload)
        available = self.settings.context_length - tokens["count"]
        if available <= 0:
            raise ContextExhausted
        payload.update(
            max_tokens=min(self.settings.max_tokens, available),
            temperature=self.settings.temperature,
            top_p=self.settings.top_p,
            seed=(self.seed + self.steps) % (2**31),
            tool_choice="auto",
        )
        return await post(client, f"{self.api_base}/v1/chat/completions", payload)

    async def _act(self, message: dict, environment) -> bool:
        try:
            call_id, command = command_from(message)
        except ValueError as exc:
            reject_turn(self.messages, message, str(exc))
            return False
        try:
            result = await environment.exec(
                f"{v.WRAPPER} {shlex.quote(command)}", timeout_sec=self.settings.command_timeout
            )
            output = (result.stdout or "") + (result.stderr or "")
            content = f"{v.truncate(output) or '(no output)'}\n\n(exit_code={result.return_code})"
        except TimeoutError:
            content = f"Command timed out after {self.settings.command_timeout} seconds."
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
        # Mentioning the marker in file contents or an observation is not submission.
        return is_submission(command)

    def _record_usage(self, response: dict) -> None:
        usage = response.get("usage") or {}
        for key in self.usage:
            self.usage[key] += usage.get(key, 0) or 0

    def _save(self, context: AgentContext) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        context.n_input_tokens = self.usage["prompt_tokens"]
        context.n_output_tokens = self.usage["completion_tokens"]
        context.metadata = {"stop_reason": self.stop_reason, "steps": self.steps, "seed": self.seed}
        for name, value in (
            ("trajectory", self.messages),
            ("usage", {**self.usage, **context.metadata}),
        ):
            path = self.logs_dir / f"{name}.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(value, indent=2) + "\n")
            temporary.replace(path)
