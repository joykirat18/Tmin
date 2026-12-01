"""Readable rendering of recorded messages without inventing missing reasoning."""

import json

from rich.console import Group
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text


def content_text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(content_text(item) for item in value)
    if isinstance(value, dict):
        return content_text(value.get("text", value.get("content", str(value))))
    return str(value)


def tool_text(call):
    function = call.get("function") or call
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return f"COMMAND · {function.get('name', 'tool')}\n{arguments}"
    if isinstance(arguments, dict):
        arguments = "\n".join(f"{key}:\n{content_text(value)}" for key, value in arguments.items())
    return f"COMMAND · {function.get('name', 'tool')}\n{arguments}"


def message_text(message, turn):
    role = message.get("role", "unknown")
    title = {
        "assistant": f"TURN {turn} · AGENT",
        "tool": "TOOL OUTPUT",
        "user": "TASK / USER",
        "system": "SYSTEM",
    }.get(role, role.upper())
    parts = [title, "─" * 60]
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if reasoning:
        parts.extend(["REASONING", content_text(reasoning)])
    content = content_text(message.get("content"))
    if content:
        parts.append(content)
    for call in message.get("tool_calls") or []:
        parts.append(tool_text(call))
    return "\n\n".join(parts)


def transcript(record):
    task = record.get("task", {}).get("data", {})
    parts = [f"TASK · {task.get('name', 'Unknown')}\n{task.get('prompt', '')}"]
    for trace in record.get("traces", []):
        parts.append(
            f"TRAJECTORY {trace.get('id', '')} · reward: {trace.get('rewards', 'unknown')} · stop: {trace.get('stop_condition', 'unknown')}"
        )
        parts.extend(trace_messages(trace))
        if trace.get("errors"):
            parts.append("ERRORS\n" + content_text(trace["errors"]))
    return "\n\n\n".join(parts)


def transcript_blocks(record):
    """Build visually distinct Rich blocks from the same recorded messages."""
    task = record.get("task", {}).get("data", {})
    blocks = [
        Panel(
            Text(task.get("prompt", "No task prompt recorded")),
            title=f"Task · {task.get('name', 'Unknown')}",
            border_style="bright_blue",
        )
    ]
    for trace in record.get("traces", []):
        blocks.append(outcome_block(trace))
        blocks.extend(trace_blocks(trace))
        if trace.get("errors"):
            blocks.append(Panel(content_text(trace["errors"]), title="Errors", border_style="red"))
    return blocks


def outcome_block(trace):
    rewards = trace.get("rewards", "unknown")
    reward = next(iter(rewards.values()), None) if isinstance(rewards, dict) else rewards
    color = "red" if reward == 0 else ("green" if reward == 1 else "yellow")
    body = Text.assemble(
        ("Reward: ", "bold"),
        (str(rewards), color),
        "   ",
        ("Stop: ", "bold"),
        str(trace.get("stop_condition", "unknown")),
    )
    return Panel(body, title=f"Trajectory · {trace.get('id', '')}", border_style=color)


def trace_blocks(trace):
    blocks = []
    turn = 0
    for node in trace.get("nodes", []):
        message = node.get("message") or {}
        if message.get("role") == "assistant":
            turn += 1
        blocks.extend(message_blocks(message, turn))
    return blocks


def message_blocks(message, turn):
    role = message.get("role", "unknown")
    blocks = []
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if reasoning:
        blocks.append(
            Panel(content_text(reasoning), title=f"Turn {turn} · Reasoning", border_style="magenta")
        )
    content = content_text(message.get("content"))
    if content:
        title, color = role_style(role, turn)
        blocks.append(Panel(content, title=title, border_style=color))
    for call in message.get("tool_calls") or []:
        blocks.append(command_block(call, turn))
    return blocks


def role_style(role, turn):
    return {
        "assistant": (f"Turn {turn} · Agent response", "green"),
        "tool": (f"Turn {turn} · Environment output", "cyan"),
        "user": ("User message", "bright_blue"),
        "system": ("System instructions", "dim white"),
    }.get(role, (role.title(), "white"))


def command_block(call, turn):
    function = call.get("function") or call
    name = function.get("name", "tool")
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            pass
    if name == "bash" and isinstance(arguments, dict) and "command" in arguments:
        body = Syntax(content_text(arguments["command"]), "bash", word_wrap=True)
    else:
        body = Text(
            content_text(arguments)
            if not isinstance(arguments, dict)
            else json.dumps(arguments, indent=2)
        )
    return Panel(Group(body), title=f"Turn {turn} · Command · {name}", border_style="bright_cyan")


def trace_messages(trace):
    turn = 0
    for node in trace.get("nodes", []):
        message = node.get("message") or {}
        if message.get("role") == "assistant":
            turn += 1
        yield message_text(message, turn)
