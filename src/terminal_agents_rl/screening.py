"""Fill a durable evaluation grid through one call, independent of the backend."""

import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from pydantic import JsonValue

from terminal_agents_rl.persistent_rollouts import run_pending
from terminal_agents_rl.rollout_records import CollectionManifest, RolloutCodec
from terminal_agents_rl.rollout_store import open_store
from terminal_agents_rl.screening_plan import ScreeningTask as ScreeningTask
from terminal_agents_rl.screening_plan import plan_requests, positive_integer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Evaluator[Input, Output]:
    """The execution binding and its immutable behavioral/provenance settings.

    Settings must identify the actual model, sampling, harness, runtime and code.
    They are an equality guard, not introspection of the callable or remote server.
    Record credential variable names, never secret values. The caller owns backend
    startup/shutdown and must not mutate settings or inputs during screening.
    """

    run: Callable[[Input], Awaitable[Output]]
    codec: RolloutCodec[Input, Output]
    settings: dict[str, JsonValue]
    timeout_sec: float

    def __post_init__(self) -> None:
        if not isfinite(self.timeout_sec) or self.timeout_sec <= 0:
            raise ValueError("timeout_sec must be finite and positive")

    def manifest(self) -> CollectionManifest:
        return CollectionManifest(
            settings={
                "screening_version": 1,
                "evaluator": self.settings,
                "timeout_sec": self.timeout_sec,
            }
        )


@dataclass(frozen=True)
class ScreeningRun:
    """Execution receipt, not a task-quality report; saved failures count as done."""

    collection: Path
    total_requests: int
    executed_now: int


async def screen[Input, Output](
    *,
    collection: Path,
    tasks: Sequence[ScreeningTask[Input]],
    evaluator: Evaluator[Input, Output],
    repeats: int,
    concurrency: int,
) -> ScreeningRun:
    """Ensure these tasks have at least ``repeats`` cells, then finish pending work.

    Repeats are totals, not increments. Existing cells are never removed, including
    pending work for omitted tasks. Changed inputs/settings are rejected before
    execution. Concurrency may change. Results are persisted as they arrive, with
    at-least-once execution for unsaved cells and no retries of saved failures.

    Cancellation propagates after workers and in-progress publication are joined.
    Resubmit the same call after interruption, including during plan publication.
    Real collections must be on the verified global shared workspace mount.
    """
    positive_integer(concurrency, "concurrency")
    requests = plan_requests(tuple(tasks), repeats=repeats, timeout_sec=evaluator.timeout_sec)
    with open_store(collection, evaluator.manifest(), evaluator.codec) as store:
        store.add_requests(requests)
        total = sum(1 for _ in store.iter_requests())
        logger.info(
            "Screening started collection=%s total_requests=%d concurrency=%d",
            collection,
            total,
            concurrency,
        )
        executed = 0
        async with run_pending(store, evaluator.run, concurrency=concurrency) as results:
            async for result in results:
                executed += 1
                logger.debug(
                    "Screening cell saved collection=%s id=%s executed_now=%d",
                    collection,
                    result.request_id,
                    executed,
                )
        logger.info("Screening finished collection=%s executed_now=%d", collection, executed)
        return ScreeningRun(collection, total, executed)
