"""AIME 2024+2025 single-turn, no tools: the standard math prompt, not the terminal harness.

    python aime_plain.py CONFIG          (configs/aime_plain/<model>.toml; launched by run_one.sh)

AIME with a plain prompt instead of the terminal harness. Each of the 60
problems goes to the model as one user turn,

    <problem>
    Please reason step by step, and put your final answer within \\boxed{}.

the instruction DeepSeek-R1 and Qwen use for AIME, and the last \\boxed{...} in the reply is graded
against the task's expected integer (tests/test_outputs.py). This is TMax's "None" harness setting
(Table 4: single turn, no tools). Sampling is Qwen3's recommended thinking-mode setting (temperature
0.6, top-p 0.95, top-k 20), with up to 64,000 new tokens (32,768 cut off 43% of the base model's
answers) and `samples` draws per problem; each draw index
is a repetition, so pass@1 is reported as mean and standard error over them, as for every other
benchmark here. The server, model and run layout are run.py's (prepare, serving).
"""

from __future__ import annotations

import asyncio
import json
import re
import signal
import sys
import tomllib
from pathlib import Path

import httpx
from run import interrupted, prepare, verify_workspace, write_json
from score import score

from terminal_agents_rl.eval_server import serving

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
HEADER_LINES = 3  # Harbor's two answer-file instructions and a blank line precede the problem


def problem(task_dir: Path) -> tuple[str, str]:
    """(problem text, expected integer) from a Harbor AIME task."""
    lines = (task_dir / "instruction.md").read_text().splitlines()[HEADER_LINES:]
    text = "\n".join(line.strip() for line in lines).strip()
    expected = re.search(
        r'EXPECTED_ANSWER = "(\d+)"', (task_dir / "tests/test_outputs.py").read_text()
    )
    return text, expected.group(1)


def last_boxed(text: str) -> str | None:
    """The contents of the last \\boxed{...}, with nested braces."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, i = 1, start + len("\\boxed{")
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j]
    return None


def correct(answer: str | None, expected: str) -> bool:
    if answer is None:
        return False
    digits = re.sub(r"[^0-9]", "", answer.replace("\\!", ""))
    return digits.lstrip("0") == expected.lstrip("0") and digits != ""


async def ask(client, spec, plain, name, text, expected, rep, gate) -> dict:
    body = {
        "model": spec.served_name,
        "messages": [{"role": "user", "content": f"{text}\n{INSTRUCTION}"}],
        "temperature": plain["temperature"],
        "top_p": plain["top_p"],
        "top_k": plain["top_k"],
        "max_tokens": plain["max_tokens"],
        "seed": plain["seed"] + rep,
    }
    async with gate:
        try:
            response = await client.post("/chat/completions", json=body)
            response.raise_for_status()
            choice = response.json()["choices"][0]
        except (httpx.HTTPError, KeyError, IndexError) as error:
            return {"task": name, "repetition": rep, "ok": False, "reward": None, "error": str(error),
                    "termination": "infrastructure_error"}  # fmt: skip
    content = choice["message"].get("content") or ""
    reasoning = (
        choice["message"].get("reasoning_content") or choice["message"].get("reasoning") or ""
    )
    answer = last_boxed(content) or last_boxed(reasoning)
    return {
        "task": name,
        "repetition": rep,
        "ok": True,
        "reward": 1.0 if correct(answer, expected) else 0.0,
        "answer": answer,
        "expected": expected,
        "finish_reason": choice.get("finish_reason"),
        "termination": choice.get("finish_reason") or "stop",
        "completion_tokens": None,
        "content": content,
        "reasoning": reasoning,
    }


async def generate(spec, plain, tree: Path, names: list[str], run_dir: Path) -> list[dict]:
    concurrency = spec.server.data_parallel_size * spec.server.max_sequences
    gate = asyncio.Semaphore(concurrency)
    base = f"http://127.0.0.1:{spec.server.port}/v1"
    timeout = httpx.Timeout(14400.0, connect=60.0)  # 65k tokens at a busy server can take hours
    async with httpx.AsyncClient(
        base_url=base, timeout=timeout, headers={"Authorization": "Bearer EMPTY"}
    ) as client:
        jobs = []
        for name in names:
            text, expected = problem(tree / name)
            jobs += [
                ask(client, spec, plain, name, text, expected, rep, gate)
                for rep in range(plain["samples"])
            ]
        rows = []
        for done in asyncio.as_completed(jobs):
            rows.append(await done)
            if len(rows) % 20 == 0:
                write_json(
                    run_dir / "progress.json", {"completed": len(rows), "expected": len(jobs)}
                )
    return rows


def main() -> None:
    from terminal_agents_rl import verifiers_runtime

    verifiers_runtime.register()
    # SIGTERM unwinds serving() so its vLLM server stops too.
    signal.signal(signal.SIGTERM, interrupted)
    config_path = Path(sys.argv[1])
    config = tomllib.loads(config_path.read_text())
    plain = config["plain"]
    spec, run_dir, provenance, tree, names = prepare(config, config_path, verify_workspace())
    provenance["prompt"] = {"template": "{problem}\n" + INSTRUCTION, **plain}
    try:
        with serving(spec, run_dir):
            provenance["status"] = "running"
            write_json(run_dir / "run.json", provenance)
            rows = asyncio.run(generate(spec, plain, tree, names, run_dir))
        (run_dir / "traces.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        results = [{k: v for k, v in r.items() if k not in ("content", "reasoning")} for r in rows]
        write_json(run_dir / "results.json", results)
        final = score(results, names, plain["samples"])
        write_json(run_dir / "score.json", final)
        provenance["score"] = {k: final[k] for k in ("pass_at_1", "mean_reward", "completed")}
        provenance["status"] = "complete"
    except BaseException as error:
        provenance.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(run_dir / "run.json", provenance)


if __name__ == "__main__":
    main()
