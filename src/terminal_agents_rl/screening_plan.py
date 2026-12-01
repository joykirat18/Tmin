"""Stable coordinates for an append-only task/repeat grid; no execution or I/O."""

import json
from collections.abc import Sequence
from dataclasses import dataclass

from terminal_agents_rl.rollouts import RolloutRequest


@dataclass(frozen=True)
class ScreeningTask[Input]:
    """A stable, collection-wide task identity and its evaluator input.

    Use namespaced IDs across suites. Inputs must contain or identify pinned task
    contents; a path alone cannot detect edits to the files behind it.
    """

    id: str
    input: Input

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("task ID must not be blank")


def positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def plan_requests[Input](
    tasks: Sequence[ScreeningTask[Input]], *, repeats: int, timeout_sec: float
) -> list[RolloutRequest[Input]]:
    """Expand total repeats into stable cells, independent of task order or batch.

    Repeat indices start at zero. JSON tuple encoding avoids delimiter collisions
    without hiding the coordinates in a hash. The store handles safe filenames.
    """
    positive_integer(repeats, "repeats")
    if len({task.id for task in tasks}) != len(tasks):
        raise ValueError("task IDs must be unique")
    return [
        RolloutRequest(
            id=json.dumps([task.id, repeat], ensure_ascii=False, separators=(",", ":")),
            input=task.input,
            timeout_sec=timeout_sec,
            metadata={"task": task.id, "repeat": repeat},
        )
        for task in tasks
        for repeat in range(repeats)
    ]
