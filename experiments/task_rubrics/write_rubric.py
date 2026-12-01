"""Write a task's criteria with one Luna call over its task bundle (bundle.py): no rollouts.

    uv run --env-file .env python experiments/task_rubrics/write_rubric.py \
        --version v1 task_a task_b ...

The prompt is SPEC_BRIEF.md and the task's bundle. The reply must be the criteria JSON
(criteria.py); it is compiled into a rubric and validated with the model the training judge
loads, and an invalid reply is sent back with the error, up to ATTEMPTS calls. Writes
workspace/experiments/task_rubrics/rubrics/<version>/<task>.json (the
compiled rubric the judge loads), <task>.criteria.json (the writer's reply), the call records,
and the brief used. A task with a rubric on disk is skipped. Rubrics up to v1 were written
straight in the rubric format by an earlier version of this script (git history).
"""

import argparse
import asyncio
import json
import shutil

from bundle import HERE, OUT, bundle
from criteria import Criteria, compile_rubric
from pydantic import ValidationError

from terminal_agents_rl.rollout_judge.judge import LunaJudgeConfig, openrouter_transport

MODEL = "openai/gpt-6-luna"
ATTEMPTS = 3
INSTRUCTIONS = """You are writing the grading criteria for the task below. Follow the brief exactly.
The bundle holds the instruction the agent sees, the files that build its container, and the
verifier's files. Reply with the JSON only, no other text."""


def prompt(task: str) -> str:
    brief = (HERE / "SPEC_BRIEF.md").read_text()
    return "\n\n".join([INSTRUCTIONS, brief, bundle(task).read_text()])


def check(task: str, content: str | None) -> tuple[Criteria | None, str]:
    try:
        spec = Criteria.model_validate_json((content or "").strip())
        compile_rubric(spec)
    except ValidationError as error:
        return None, str(error)[:2000]
    if spec.task != task:
        return None, f"`task` must be {task!r}"
    return spec, ""


def reply_of(status: int, payload) -> tuple[str | None, float]:
    if status != 200 or not isinstance(payload, dict):
        return None, 0.0
    message = (payload.get("choices") or [{}])[0].get("message") or {}
    return message.get("content"), float((payload.get("usage") or {}).get("cost") or 0.0)


async def write(send, task: str, folder) -> None:
    messages = [{"role": "user", "content": prompt(task)}]
    calls, rubric = [], None
    for attempt in range(1, ATTEMPTS + 1):
        body = {
            "model": MODEL,
            "messages": messages,
            "max_tokens": 32768,
            "response_format": {"type": "json_object"},
        }
        status, payload = await send(body)
        content, cost = reply_of(status, payload)
        rubric, error = check(task, content)
        if status != 200:
            error = f"HTTP {status}: {str(payload)[:500]}"
        calls.append({"attempt": attempt, "status": status, "cost_usd": cost, "error": error})
        if rubric is not None:
            (folder / f"{task}.criteria.json").write_text(rubric.model_dump_json(indent=1))
            compiled = compile_rubric(rubric)
            (folder / f"{task}.json").write_text(compiled.model_dump_json(by_alias=True, indent=1))
            break
        messages += [
            {"role": "assistant", "content": content or ""},
            {
                "role": "user",
                "content": f"That is not valid: {error}\nReply with the corrected JSON only.",
            },
        ]
    (folder / f"{task}.calls.json").write_text(json.dumps(calls, indent=1))
    spent = sum(c["cost_usd"] for c in calls)
    print(
        f"{task}: {'ok' if rubric else 'FAILED'} after {len(calls)} call(s), ${spent:.3f}",
        flush=True,
    )


async def main(version: str, tasks: list[str], concurrency: int) -> None:
    folder = OUT / "rubrics" / version
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(HERE / "SPEC_BRIEF.md", folder / "SPEC_BRIEF.md")
    send = openrouter_transport(LunaJudgeConfig(request_timeout_sec=900))
    limit = asyncio.Semaphore(concurrency)

    async def bounded(task: str) -> None:
        async with limit:
            await write(send, task, folder)

    todo = [t for t in tasks if not (folder / f"{t}.json").exists()]
    await asyncio.gather(*(bounded(t) for t in todo))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("tasks", nargs="+")
    args = parser.parse_args()
    asyncio.run(main(args.version, args.tasks, args.concurrency))
