"""Render a Vanillux v2 rollout and its task's environment files into a judge prompt.

Promoted from an internal judge-calibration study and task_context.py
. The text is the same as there, so a prompt filled here matches the one the judge-calibration study's
judges saw; tests compare the two by hash. Nothing is truncated.

The transcript is rendered from a trace as JSON (a stored trace file, or a live trace's
`model_dump(mode="json")`): the task prompt and, for every sampled assistant turn, its
reasoning, any visible message, every command it issued and every tool reply that followed.
"""

import json
import re
from pathlib import Path

PLACEHOLDER = re.compile(r"\{(environment|transcript)\}")
# Build files first: they say what was installed and what was left lying around.
FIRST = ["environment/Dockerfile", "environment/base_install.sh", "environment/post_install.sh"]


def message_text(content) -> str:
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content)
    return content or ""


def commands_of(message: dict) -> list[str]:
    commands = []
    for call in message.get("tool_calls") or []:
        try:
            commands.append(json.loads(call["arguments"]).get("command") or "")
        except (json.JSONDecodeError, AttributeError, TypeError):
            commands.append(str(call.get("arguments")))
    return commands


def task_prompt(trace: dict) -> str:
    text = message_text(trace["nodes"][1]["message"]["content"])
    return text.removeprefix("Please solve this task:").strip()


def tool_replies(nodes: list[dict], index: int) -> list[str]:
    """The tool messages that directly follow the assistant node at `index`."""
    replies = []
    for node in nodes[index + 1 :]:
        if node["message"]["role"] != "tool":
            break
        replies.append(message_text(node["message"]["content"]))
    return replies


def turns(trace: dict):
    """(reasoning, visible text, commands, tool replies) for each sampled assistant turn."""
    nodes = trace["nodes"]
    for index, node in enumerate(nodes):
        message = node["message"]
        if message["role"] == "assistant" and node.get("sampled") is not False:
            yield (
                message.get("reasoning_content") or "",
                message_text(message.get("content")),
                commands_of(message),
                tool_replies(nodes, index),
            )


def render_turn(number: int, turn: tuple) -> str:
    thought, text, commands, replies = turn
    lines = [f"===== TURN {number}"]
    if thought.strip():
        lines += ["--- reasoning", thought.strip()]
    if text.strip():
        lines += ["--- message", text.strip()]
    lines += [part for command in commands for part in ("--- command", command)]
    if not commands:
        lines += ["--- command", "(no command)"]
    lines += [part for reply in replies for part in ("--- output", reply)]
    return "\n".join(lines)


def render_transcript(trace: dict) -> str:
    parts = ["##### TASK GIVEN TO THE AGENT", task_prompt(trace), "##### TRAJECTORY"]
    parts += [render_turn(number, turn) for number, turn in enumerate(turns(trace), 1)]
    return "\n\n".join(parts)


def _is_text(path: Path) -> bool:
    try:
        path.read_text()
    except UnicodeDecodeError:
        return False
    return True


def _file_block(task_dir: Path, path: Path) -> str:
    name = path.relative_to(task_dir)
    if not _is_text(path):
        return f"=== {name} (binary, {path.stat().st_size} bytes)"
    return f"=== {name}\n{path.read_text().rstrip()}"


def render_environment(task_dir: Path) -> str:
    """The files that built the agent's environment; the verifier's tests are not included."""
    environment = task_dir / "environment"
    if not environment.is_dir():
        raise FileNotFoundError(f"no environment directory in task {task_dir}")
    files = sorted(path for path in environment.rglob("*") if path.is_file())
    first = [task_dir / name for name in FIRST if (task_dir / name).exists()]
    ordered = first + [path for path in files if path not in first]
    parts = ["##### HOW THE AGENT'S ENVIRONMENT WAS BUILT (the agent did not see these files)"]
    parts += [_file_block(task_dir, path) for path in ordered]
    return "\n\n".join(parts)


def fill(template: str, trace: dict, task_dir: Path) -> str:
    """The prompt for one rollout, substituting each placeholder in the template once."""
    values = {
        "environment": render_environment(task_dir),
        "transcript": "##### AGENT TRANSCRIPT\n\n" + render_transcript(trace),
    }
    return PLACEHOLDER.sub(lambda match: values[match[1]], template)
