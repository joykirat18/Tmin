"""The rollout judge as a verifiers judge plugin, plugged on the taskset.

    [[taskset.task.judges]]
    id = "tarl-rollout-judge"
    judge = { type = "luna", prompt = "v13b" }
    shaping = { type = "zero_defeated_scale_wrong", flawed_scale = 0.5 }

`Task.score` runs the task's own rewards (the verifier's `solved`) before plugged judges, and
`trace.reward` is the sum of the named rewards. The plugin judges only rollouts the verifier
rewarded, shapes the reward from the report, and returns the change as `rollout_judge`, so
`rewards/solved` and `rewards/rollout_judge` stay separately visible. Shaping happens before
advantages are computed and before the curriculum pool sees the reward. If the judge fails,
the rollout keeps the verifier's reward and the failure is counted.

Per rollout it records metrics under `judge/` (aggregated per step by prime-rl) and, when an
archive directory is known, writes the verdict with the full judge prompt and every attempt to
`<archive>/<trace id>.json`. The archive is `archive_dir`, else `$TARL_RUN_DIR/judge_verdicts`.
"""

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from terminal_agents_rl.rollout_judge import contract
from terminal_agents_rl.rollout_judge.judge import (
    Judge,
    JudgeInput,
    JudgeReport,
    LunaJudge,
    LunaJudgeConfig,
    check_openrouter_key,
)
from terminal_agents_rl.rollout_judge.shaping import (
    Shaper,
    ShapingConfig,
    build_shaper,
)

if TYPE_CHECKING:
    from verifiers.v1.trace import Trace

logger = logging.getLogger(__name__)
REWARD = "rollout_judge"
GRADES = ("kept", "scaled", "zeroed", "failed")


def build_judge(config: LunaJudgeConfig) -> Judge:
    return LunaJudge(config)


def check_compatible(judge: LunaJudgeConfig, shaping: ShapingConfig) -> None:
    accepts = build_shaper(shaping).accepts
    if judge.prompt not in accepts:
        raise ValueError(
            f"shaper {shaping.type!r} understands prompts {sorted(accepts)}, "
            f"not the judge's {judge.prompt!r}"
        )


def verifier_reward(trace: "Trace") -> float:
    reward = trace.rewards.get("solved")
    return 0.0 if reward is None else reward.value


def grade(report: JudgeReport | None, verifier: float, shaped: float) -> str:
    if report is None:
        return "failed"
    if shaped == verifier:
        return "kept"
    return "zeroed" if shaped == 0 else "scaled"


def answer_metrics(report: JudgeReport) -> dict[str, float]:
    """One-hot answers per item, so each metric's mean is the share of reports giving it."""
    out = {}
    for item, check in report.checklist.items():
        for option in contract.answers(report.prompt, item):
            out[f"judge/item/{item}/{option}"] = float(check.answer == option)
    for option in contract.KEEP_REWARD:
        out[f"judge/keep_reward/{option}"] = float(report.keep_reward == option)
    return out


def judged_metrics(
    calls: list[dict], report: JudgeReport | None, graded: str, scale: float
) -> dict[str, float]:
    attempts = [call for call in calls if call.get("attempt", 0) >= 1]
    out = {
        "judge/judged": 1.0,
        "judge/failed": float(report is None),
        "judge/attempts": float(len(attempts)),
        "judge/cost_usd": sum(call.get("cost_usd", 0.0) for call in calls),
        "judge/seconds": sum(call.get("seconds", 0.0) for call in attempts),
        "judge/reward_scale": scale,
    }
    out |= {f"judge/grade/{name}": float(graded == name) for name in GRADES}
    if report is not None:
        out |= answer_metrics(report)
    return out


# Only `judge/judged` goes on unrewarded rollouts: prime-rl averages each metric over the
# rollouts that carry it, so every other judge/ metric is a mean over judged rollouts.
UNJUDGED = {"judge/judged": 0.0}


def archive_dir(configured: str) -> Path | None:
    if configured:
        return Path(configured)
    run_dir = os.environ.get("TARL_RUN_DIR")
    if not run_dir:
        logger.warning("no archive_dir and no TARL_RUN_DIR: judge verdicts are only in traces")
        return None
    return Path(run_dir) / "judge_verdicts"


def write_record(folder: Path, name: str, record: dict) -> None:
    """Atomically, so a crash leaves the old file or the new one, never half of one."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(record, ensure_ascii=False))
    partial.replace(path)


def plugin_class():
    from pydantic import model_validator
    from verifiers.v1.configs.judge import JudgeConfig
    from verifiers.v1.judge import Judge as VerifiersJudge
    from verifiers.v1.types import ID

    class RolloutJudgeConfig(JudgeConfig):
        id: ID = "tarl-rollout-judge"
        name: str = REWARD
        # The inherited endpoint fields are unused (the judge part has its own); these
        # defaults only keep verifiers from looking up a Prime Intellect account.
        base_url: str = "https://openrouter.ai/api/v1"
        api_key_var: str = "OPENROUTER_API_KEY"
        model: str = "openai/gpt-6-luna"
        judge: LunaJudgeConfig = LunaJudgeConfig()
        shaping: ShapingConfig
        archive_dir: str = ""
        """Where verdicts are written; empty means `$TARL_RUN_DIR/judge_verdicts`."""

        @model_validator(mode="after")
        def shaper_understands_judge(self):
            if self.prompt is not None:
                # verifiers would read it as a prompt file and fail every rollout's scoring.
                raise ValueError("set the judge's prompt version under `judge.prompt`")
            check_compatible(self.judge, self.shaping)
            check_openrouter_key(self.judge)
            return self

    class RolloutJudgePlugin(VerifiersJudge[float, RolloutJudgeConfig]):
        def __init__(self, config: RolloutJudgeConfig | None = None) -> None:
            super().__init__(config)
            self.judge: Judge = build_judge(self.config.judge)
            self.shaper: Shaper = build_shaper(self.config.shaping)

        async def score(self, task, trace) -> dict[str, float]:
            verifier = verifier_reward(trace)
            if verifier == 0:
                trace.record_metrics(UNJUDGED)
                return {REWARD: 0.0}
            rollout = JudgeInput(task, trace)
            report, shaped = await self.judged(rollout, verifier)
            graded = grade(report, verifier, shaped)
            calls = trace.info.get("judge_calls", [])
            trace.record_metrics(judged_metrics(calls, report, graded, shaped / verifier))
            await self.archive(rollout, report, verifier, shaped, graded)
            return {REWARD: shaped - verifier}

        async def judged(self, rollout: JudgeInput, verifier: float):
            """The report and shaped reward; a judge or shaper that raises is a failed
            judgement, so the rollout keeps the verifier's reward instead of erroring."""
            try:
                report = await self.judge.judge(rollout)
                if report is None:
                    return None, verifier
                return report, self.shaper.shape(verifier, report)
            except Exception as error:  # noqa: BLE001 - recorded and counted, never fatal
                logger.exception("rollout judge failed on trace %s", rollout.trace.id)
                rollout.trace.info.setdefault("judge_calls", []).append(
                    {
                        "attempt": 0,
                        "status": "plugin_error",
                        "cost_usd": 0.0,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                return None, verifier

        async def archive(self, rollout: JudgeInput, report, verifier, shaped, graded) -> None:
            """The only full copy of the prompt; the trace keeps its hash."""
            folder = archive_dir(self.config.archive_dir)
            if folder is None:
                return
            task, trace = rollout.task, rollout.trace
            record = {
                "trace_id": trace.id,
                "task": task.name,
                "verifier_reward": verifier,
                "shaped_reward": shaped,
                "grade": graded,
                "shaping": self.config.shaping.model_dump(),
                "report": report.to_json() if report is not None else None,
                "judge_prompt": {**trace.info.get("judge_prompt", {}), "text": rollout.prompt_text},
                "judge_calls": trace.info.get("judge_calls", []),
            }
            try:
                await asyncio.to_thread(write_record, folder, str(trace.id), record)
            except Exception:  # noqa: BLE001 - the verdict is still in the trace's info
                logger.exception("could not archive the judge verdict for trace %s", trace.id)

    return RolloutJudgeConfig, RolloutJudgePlugin
