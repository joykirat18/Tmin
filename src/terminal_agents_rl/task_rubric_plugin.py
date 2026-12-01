"""The task-rubric judge as a verifiers judge plugin, plugged on the taskset.

    [[taskset.task.judges]]
    id = "tarl-task-rubric-judge"
    rubric_dir = "/path/to/rubrics"

Unlike the rollout judge, it judges every rollout, failed ones included, so that fails are
ordered too. The reward comes from the task's rubric (see `terminal_agents_rl.task_rubric`)
and is returned as `rubric_judge`, the change from the verifier's `solved`. A task without a
rubric, or a judgement that fails, keeps the verifier's reward and is counted.
"""

import asyncio
import logging
import os
from pathlib import Path

from terminal_agents_rl import task_rubric
from terminal_agents_rl.rollout_judge.judge import (
    LunaJudgeConfig,
    check_openrouter_key,
    openrouter_transport,
)
from terminal_agents_rl.rollout_judge.plugin import verifier_reward, write_record

logger = logging.getLogger(__name__)
REWARD = "rubric_judge"


def archive_dir() -> Path | None:
    run_dir = os.environ.get("TARL_RUN_DIR")
    return Path(run_dir) / "rubric_verdicts" if run_dir else None


def metrics(calls: list[dict], reply: dict | None, solved: bool, shaped: float) -> dict:
    out = {
        "rubric/judged": 1.0,
        "rubric/no_rubric": 0.0,
        "rubric/failed": float(reply is None),
        "rubric/attempts": float(len(calls)),
        "rubric/cost_usd": sum(call.get("cost_usd", 0.0) for call in calls),
        "rubric/seconds": sum(call.get("seconds", 0.0) for call in calls),
    }
    side = "pass" if solved else "fail"
    out[f"rubric/{side}_reward"] = shaped
    return out


def plugin_class():
    from verifiers.v1.configs.judge import JudgeConfig
    from verifiers.v1.judge import Judge as VerifiersJudge
    from verifiers.v1.types import ID

    class TaskRubricJudgeConfig(JudgeConfig):
        id: ID = "tarl-task-rubric-judge"
        name: str = REWARD
        base_url: str = "https://openrouter.ai/api/v1"
        api_key_var: str = "OPENROUTER_API_KEY"
        model: str = "openai/gpt-6-luna"
        rubric_dir: str
        attempts: int = 5
        max_tokens: int = 32768
        request_timeout_sec: float = 600.0
        chat_template_kwargs: dict = {}
        """Sent with every request, e.g. `{ reasoning_effort = "low" }` for a local Qwen3.8."""

        def model_post_init(self, context) -> None:
            if not Path(self.rubric_dir).is_dir():
                raise ValueError(f"rubric_dir {self.rubric_dir} is not a directory")
            if "openrouter.ai" in self.base_url:
                check_openrouter_key(self.endpoint())
            else:  # a local server takes any key; the transport only needs one set
                os.environ.setdefault(self.api_key_var, "EMPTY")

        def endpoint(self) -> LunaJudgeConfig:
            return LunaJudgeConfig(
                model=self.model,
                base_url=self.base_url,
                api_key_var=self.api_key_var,
                request_timeout_sec=self.request_timeout_sec,
            )

    class TaskRubricJudgePlugin(VerifiersJudge[float, TaskRubricJudgeConfig]):
        def __init__(self, config: TaskRubricJudgeConfig | None = None) -> None:
            super().__init__(config)
            self.send = openrouter_transport(self.config.endpoint())

        async def score(self, task, trace) -> dict[str, float]:
            verifier = verifier_reward(trace)
            rubric = task_rubric.load(self.config.rubric_dir, task.name)
            if rubric is None:
                trace.record_metrics({"rubric/judged": 0.0, "rubric/no_rubric": 1.0})
                return {REWARD: 0.0}
            solved = verifier > 0
            shaped, reply, calls = await self.judged(rubric, trace, solved, verifier)
            trace.info["rubric_calls"] = calls
            trace.record_metrics(metrics(calls, reply, solved, shaped))
            await self.archive(task, trace, rubric, reply, calls, verifier, shaped)
            return {REWARD: shaped - verifier}

        def extra(self) -> dict | None:
            kwargs = self.config.chat_template_kwargs
            return {"chat_template_kwargs": kwargs} if kwargs else None

        async def judged(self, rubric, trace, solved: bool, verifier: float):
            """The shaped reward, the reply and the attempts; any failure keeps the verifier's
            reward."""
            try:
                reply, calls = await task_rubric.judge(
                    self.send,
                    self.config.model,
                    rubric,
                    trace.model_dump(mode="json", include={"nodes"}),
                    solved,
                    attempts=self.config.attempts,
                    max_tokens=self.config.max_tokens,
                    timeout=self.config.request_timeout_sec,
                    extra=self.extra(),
                )
            except Exception as error:  # noqa: BLE001 - recorded and counted, never fatal
                logger.exception("rubric judge failed on trace %s", trace.id)
                return verifier, None, [{"status": "plugin_error", "error": str(error)}]
            if reply is None:
                return verifier, None, calls
            answers = {q: a["answer"] for q, a in reply["answers"].items()}
            return task_rubric.reward(rubric, answers, solved), reply, calls

        async def archive(self, task, trace, rubric, reply, calls, verifier, shaped) -> None:
            folder = archive_dir()
            if folder is None:
                return
            record = {
                "trace_id": trace.id,
                "task": task.name,
                "verifier_reward": verifier,
                "shaped_reward": shaped,
                "reply": reply,
                "calls": calls,
            }
            try:
                await asyncio.to_thread(write_record, folder, str(trace.id), record)
            except Exception:  # noqa: BLE001 - the verdict is still in the trace's info
                logger.exception("could not archive the rubric verdict for trace %s", trace.id)

    return TaskRubricJudgeConfig, TaskRubricJudgePlugin
