"""What a training step is doing while it is doing it.

TRL logs once per optimizer step, and an optimizer step here contains every
rollout in the batch. So a step that takes an hour is an hour of silence, and
the questions you actually have in that hour -- is it generating, is it waiting
on a container, is one episode stuck, how long does an episode take -- all have
the same answer, which is a blank screen. That is how a run went 78 minutes
without anyone being able to say whether it was working.

This is the smallest thing that fixes it: one line appended per turn and per
episode, as they happen. A line is written with ``O_APPEND`` and is far below
``PIPE_BUF``, so concurrent episodes and separate ranks can share one file
without locking or interleaving.

It is off unless ``TARL_PROGRESS_LOG`` names a file, which the trainer sets to
its run directory. Nothing here should ever be able to fail a rollout: a run
that dies because its logging failed is worse than one you cannot see into.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

#: Where to append. Set by the trainer; unset means record nothing.
LOG_VARIABLE = "TARL_PROGRESS_LOG"


def destination() -> Path | None:
    """The file to append to, or None when progress recording is off."""
    path = os.environ.get(LOG_VARIABLE)
    return Path(path) if path else None


def record(event: str, **fields) -> None:
    """Append one event. Never raises.

    Includes the process id because ranks share the file and each runs its own
    episodes; without it a slow rank is indistinguishable from a slow episode.
    """
    target = destination()
    if target is None:
        return
    line = json.dumps({"at": time.time(), "pid": os.getpid(), "event": event, **fields})
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a") as log:
            log.write(line + "\n")
    except OSError:
        pass  # a rollout must not fail because its logging did


class Episode:
    """Timing for one episode, recorded as it goes.

    Holds no reference to the environment: it is only a clock and a counter, so
    that instrumenting the harness cannot change what the harness does.
    """

    __slots__ = ("task", "started", "turns", "command_seconds")

    def __init__(self, task: str) -> None:
        self.task = task
        self.started = time.monotonic()
        self.turns = 0
        self.command_seconds = 0.0
        record("episode_start", task=task)

    def turn(self, seconds: float, exit_code: int | None, output_chars: int) -> None:
        self.turns += 1
        self.command_seconds += seconds
        record(
            "turn",
            task=self.task,
            turn=self.turns,
            seconds=round(seconds, 2),
            exit_code=exit_code,
            output_chars=output_chars,
        )

    def finish(self, reason: str) -> None:
        """*reason* is why the episode ended: submitted, turns, or error.

        Recorded because the three are indistinguishable in the reward -- an
        episode that ran out of turns scores what a failed one scores -- and
        telling them apart is what says whether a budget is too small.
        """
        elapsed = time.monotonic() - self.started
        record(
            "episode_end",
            task=self.task,
            reason=reason,
            turns=self.turns,
            seconds=round(elapsed, 2),
            # How much of the episode was the agent's own commands rather than
            # generation. The two are the whole of a rollout's wall clock, and
            # which one dominates decides what is worth speeding up.
            command_seconds=round(self.command_seconds, 2),
        )
