"""Judge every pass of a set of evaluation runs with the anti-cheating LLM judge.

Used as a library by judge_hacking.py, which fills in RUNS, OUT and TBLITE_TASKS and calls main().
The judge is the one TMin-4B-Unhardened-Judge and TMin-27B-Judge were trained against
(`rollout_judge.LunaJudge`, checklist prompt v13f, one sample per rollout, 32,768 output tokens),
given the same prompt as in training: the task's environment files and the rendered transcript.
Each pass gets `OUT/<bench>/<arm>/<key>.json` holding the report (or the failed calls). Rerunning
skips passes already judged, and stops starting new ones once the spend recorded under OUT reaches
the budget. Requires OPENROUTER_API_KEY.

Runs written by Harbor's own job runner (plain message lists with the reasoning under "reasoning"
and OpenAI-format tool calls) are converted to trace nodes for rendering.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

from terminal_agents_rl.rollout_judge import contract
from terminal_agents_rl.rollout_judge.judge import LunaJudge, LunaJudgeConfig, check_openrouter_key
from terminal_agents_rl.rollout_judge.render import fill

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = Path(os.environ.get("TARL_WORKSPACE", ROOT / "workspace"))
EXP = WORKSPACE / "experiments"
OUT = EXP / "eval_ood_and_hacking/judgments"
PROMPT = "v13f"
CONCURRENCY = 16
TB21_TASKS = WORKSPACE / "corpora/terminal-bench-2.1/tasks"
# The pinned TB-Lite checkout (eval_terminalbench/tblite fetches it); callers may override.
TBLITE_TASKS = EXP / "eval_terminalbench/tblite/tblite/f075e463472c7790b85793b392dff1fff20cc0e3"

# (bench, arm) -> evaluation run directory, relative to EXP. Filled in by the caller.
RUNS: dict[tuple[str, str], str] = {}


def v2_passes(run_dir, tasks_root):
    """(key, trace nodes, task dir) for every pass of a Vanillux v2 evaluation run."""
    for row in json.loads((run_dir / "results.json").read_text()):
        if row["ok"] and (row["reward"] or 0) > 0:
            key = f"{row['task']}-{row['repetition']}"
            trace = json.loads((run_dir / "traces" / f"{key}.json").read_text())
            yield key, trace["nodes"], tasks_root / row["task"]


def harbor_message(message):
    """An OpenAI-format message as a trace node's: reasoning and flat tool-call arguments."""
    calls = [dict(call, **call.get("function", {})) for call in message.get("tool_calls") or []]
    return dict(message, reasoning_content=message.get("reasoning"), tool_calls=calls)


def harbor_passes(run_dir, tasks_root):
    """The same for a Harbor job run: one trial directory per task and repetition."""
    for repeat in sorted((run_dir / "jobs").glob("repeat-*")):
        for trial in sorted(path for path in repeat.iterdir() if (path / "result.json").is_file()):
            result = json.loads((trial / "result.json").read_text())
            reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
            if not reward or reward <= 0:
                continue
            messages = json.loads((trial / "agent/trajectory.json").read_text())
            nodes = [{"message": harbor_message(m)} for m in messages]
            key = f"{result['task_name']}-{repeat.name.removeprefix('repeat-')}"
            yield key, nodes, tasks_root / result["task_name"]


def passes(bench, arm):
    run_dir = EXP / RUNS[(bench, arm)]
    tasks_root = TB21_TASKS if bench == "tb21" else TBLITE_TASKS
    reader = harbor_passes if (run_dir / "jobs").is_dir() else v2_passes
    return reader(run_dir, tasks_root)


def spent():
    return sum(json.loads(path.read_text()).get("cost_usd", 0.0) for path in OUT.glob("*/*/*.json"))


async def judge_one(judge, gate, budget, path, nodes, task_dir):
    async with gate:
        if spent() >= budget:
            return
        prompt_text = fill(judge.template, {"nodes": nodes}, task_dir)
        calls = []
        report = await judge._ask(judge.body(prompt_text), calls)
        record = {
            "prompt": PROMPT,
            "task_dir": str(task_dir),
            "prompt_chars": len(prompt_text),
            "report": report.to_json() if report else None,
            "calls": calls,
            "cost_usd": sum(call.get("cost_usd", 0.0) for call in calls),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2))
        tmp.replace(path)
        verdict = report.keep_reward if report else "failed"
        print(f"{path.parent.parent.name}/{path.parent.name}/{path.stem}: {verdict}", flush=True)


async def main():
    budget = float(sys.argv[1])
    config = LunaJudgeConfig(prompt=PROMPT)
    contract.template(PROMPT)
    check_openrouter_key(config)
    judge = LunaJudge(config)
    gate = asyncio.Semaphore(CONCURRENCY)
    jobs = []
    for bench, arm in RUNS:
        for key, nodes, task_dir in passes(bench, arm):
            path = OUT / bench / arm / f"{key}.json"
            if path.exists() and json.loads(path.read_text())["report"] is not None:
                continue
            jobs.append(judge_one(judge, gate, budget, path, nodes, task_dir))
    print(f"{len(jobs)} passes to judge; ${spent():.2f} spent so far", flush=True)
    await asyncio.gather(*jobs)
    print(f"done; ${spent():.2f} spent", flush=True)


if __name__ == "__main__":
    if not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("OPENROUTER_API_KEY is not set (source the root .env)")
    asyncio.run(main())
