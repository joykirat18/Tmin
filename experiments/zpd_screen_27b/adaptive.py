"""Sequential per-task screening: confirm ZPD tasks as early as possible.

Stage 1 and stage 2 run as one pass. Each task runs 4 rollouts; 0/4 or 4/4 rejects it, and
1-3 passes earn it 4 more straight away. At 8 rollouts it is confirmed if it passed 2-6 times,
a pass rate in [0.2, 0.8]. Errors do not count either way (training drops errored rollouts);
they are replaced, and a task with more than ``MAX_ERRORS`` (6) is dropped.

Order is chosen for confirmations and for the image cache:

1. cells of tasks already in stage 2, so candidates are settled first;
2. the remaining cells of tasks already started, so a task's rollouts run back to back while
   its image is cached on the broker host (Docker Hub allows 100 pulls an hour);
3. a new task, in manifest order, only while confirmed + stage-2 candidates (+ tasks confirmed
   elsewhere, e.g. by the other shard) < ``target``.

The scheduler is pure bookkeeping; the caller supplies ``run_cell`` and persists results.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field

STAGE1 = 4
STAGE2 = 8
BAND = (2, 6)
# Six, not two: a task's rollouts run side by side, so one broker hiccup errors all of them at
# once (a 6 s timeout burst on one broker host once errored 27 cells and
# dropped 7 tasks under a limit of 2). A persistently broken task still fails fast: 7 quick errors.
MAX_ERRORS = 6

SKIP = "skip"
"""A cell that never really ran: its image could not be built (e.g. Docker Hub timed out).

It counts neither as a result nor as an error, and the task gets a fresh repeat instead. A
Docker Hub blip fails every parallel repeat of a task within seconds, so counting these as
errors would drop healthy tasks.
"""

FILLER = "disk-filler"
"""A cell whose sandbox the broker host's disk guard removed for writing too much.

The task is dropped at once: a runaway writes 20-40 GB before the cap catches it, and a shared
disk cannot absorb several (one broker host once reached 3 GB free).
"""

Outcome = bool | None | str  # passed, failed, None for an error, SKIP or FILLER


@dataclass
class TaskState:
    name: str
    order: int
    outcomes: dict[int, Outcome] = field(default_factory=dict)
    inflight: set[int] = field(default_factory=set)
    skipped: set[int] = field(default_factory=set)
    filler: bool = False

    @property
    def scored(self) -> list[bool]:
        return [o for o in self.outcomes.values() if o is not None]

    @property
    def errors(self) -> int:
        return sum(o is None for o in self.outcomes.values())

    @property
    def started(self) -> bool:
        return bool(self.outcomes or self.inflight or self.skipped)

    @property
    def in_stage2(self) -> bool:
        return self.verdict() is None and len(self.scored) >= STAGE1

    def verdict(self) -> str | None:
        """``zpd``, ``reject`` or ``dropped`` once decided, else None."""
        if self.filler or self.errors > MAX_ERRORS:
            return "dropped"
        n, k = len(self.scored), sum(self.scored)
        if n >= STAGE2:
            return "zpd" if BAND[0] <= k <= BAND[1] else "reject"
        if n >= STAGE1 and k in (0, n):
            return "reject"
        if n >= STAGE1 and (k > BAND[1] or k + STAGE2 - n < BAND[0]):
            return "reject"
        return None

    def wanted(self) -> int:
        """Cells to start now: up to the current stage's count, minus scored and in flight."""
        if self.verdict() is not None:
            return 0
        goal = STAGE1 if len(self.scored) < STAGE1 else STAGE2
        return max(0, goal - len(self.scored) - len(self.inflight))

    def settle(self, repeat: int, outcome: Outcome) -> None:
        if outcome == SKIP:
            self.skipped.add(repeat)
        elif outcome == FILLER:
            self.filler = True
            self.outcomes[repeat] = None
        else:
            self.outcomes[repeat] = outcome

    def next_repeat(self) -> int:
        repeat = 0
        while repeat in self.outcomes or repeat in self.inflight or repeat in self.skipped:
            repeat += 1
        return repeat


class Scheduler:
    def __init__(
        self, names: Sequence[str], target: int, elsewhere: Callable[[], int] = lambda: 0
    ) -> None:
        """``target`` counts confirmed tasks here plus ``elsewhere()``, e.g. the other shard's."""
        self.states = {name: TaskState(name, i) for i, name in enumerate(names)}
        self.order = list(names)
        self.target = target
        self.elsewhere = elsewhere
        self.cursor = 0

    def load(self, outcomes: Iterable[tuple[str, int, Outcome]]) -> None:
        """Results already saved, from an earlier invocation."""
        for name, repeat, outcome in outcomes:
            if name in self.states:
                self.states[name].settle(repeat, outcome)

    def counts(self) -> dict[str, int]:
        verdicts = [s.verdict() for s in self.states.values() if s.started]
        return {
            "zpd": verdicts.count("zpd"),
            "reject": verdicts.count("reject"),
            "dropped": verdicts.count("dropped"),
            "stage2": sum(s.in_stage2 for s in self.states.values()),
            "started": len(verdicts),
            "inflight": sum(len(s.inflight) for s in self.states.values()),
        }

    def _open(self) -> list[TaskState]:
        return [s for s in self.states.values() if s.started and s.wanted() > 0]

    def _start_new(self) -> TaskState | None:
        counts = self.counts()
        if counts["zpd"] + counts["stage2"] + self.elsewhere() >= self.target:
            return None
        while self.cursor < len(self.order):
            state = self.states[self.order[self.cursor]]
            self.cursor += 1
            if not state.started:
                return state
        return None

    def next_cell(self) -> tuple[str, int] | None:
        """The next (task, repeat) to run, marked in flight; None if nothing should start."""
        candidates = sorted(self._open(), key=lambda s: (not s.in_stage2, s.order))
        state = candidates[0] if candidates else self._start_new()
        if state is None:
            return None
        repeat = state.next_repeat()
        state.inflight.add(repeat)
        return state.name, repeat

    def record(self, name: str, repeat: int, outcome: Outcome) -> None:
        state = self.states[name]
        state.inflight.discard(repeat)
        state.settle(repeat, outcome)


async def run(
    scheduler: Scheduler,
    run_cell: Callable[[str, int], Awaitable[Outcome]],
    *,
    concurrency: int,
    progress: Callable[[dict[str, int]], None] = lambda _counts: None,
) -> dict[str, int]:
    """Keep ``concurrency`` cells running until the scheduler has nothing left to start."""
    workers: dict[asyncio.Task[Outcome], tuple[str, int]] = {}
    try:
        while True:
            while len(workers) < concurrency and (cell := scheduler.next_cell()) is not None:
                workers[asyncio.create_task(run_cell(*cell))] = cell
            if not workers:
                return scheduler.counts()
            done, _ = await asyncio.wait(workers, return_when=asyncio.FIRST_COMPLETED)
            for worker in done:
                name, repeat = workers.pop(worker)
                scheduler.record(name, repeat, worker.result())
            progress(scheduler.counts())
    finally:
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
