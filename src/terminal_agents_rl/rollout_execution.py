"""Bounded execution with explicit lifetime; no retries or persistence policy."""

import asyncio
import logging
import time
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import asynccontextmanager
from itertools import islice

from terminal_agents_rl.rollouts import Failed, Returned, RolloutRequest, RolloutResult

logger = logging.getLogger(__name__)


async def _results[Input, Output](
    pending: Iterator[RolloutRequest[Input]],
    run: Callable[[Input], Awaitable[Output]],
    concurrency: int,
    workers: set[asyncio.Task[RolloutResult[Output]]],
) -> AsyncIterator[RolloutResult[Output]]:
    while True:
        for request in islice(pending, concurrency - len(workers)):
            workers.add(asyncio.create_task(_run(request, run)))
        if not workers:
            return
        done, _ = await asyncio.wait(workers, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            workers.remove(task)
            yield task.result()


async def _run[Input, Output](
    request: RolloutRequest[Input], run: Callable[[Input], Awaitable[Output]]
) -> RolloutResult[Output]:
    started = time.monotonic()
    deadline = asyncio.timeout(request.timeout_sec)
    logger.debug("Rollout started id=%s timeout_sec=%s", request.id, request.timeout_sec)
    try:
        async with deadline:
            value = await run(request.input)
    except Exception as error:
        logger.warning("Rollout failed id=%s type=%s", request.id, type(error).__name__)
        return Failed(
            request.id,
            time.monotonic() - started,
            type(error).__name__,
            str(error),
            traceback.format_exc(),
            deadline.expired(),
        )
    elapsed = time.monotonic() - started
    logger.debug("Rollout returned id=%s elapsed_sec=%.3f", request.id, elapsed)
    return Returned(request.id, elapsed, value)


@asynccontextmanager
async def execute[Input, Output](
    requests: Sequence[RolloutRequest[Input]],
    run: Callable[[Input], Awaitable[Output]],
    *,
    concurrency: int,
) -> AsyncIterator[AsyncIterator[RolloutResult[Output]]]:
    """Yield results as they complete; context exit cancels and joins all workers.

    IDs must be unique within this invocation. Only ``concurrency`` workers are
    allocated, so slow consumers apply backpressure.
    Deadlines start at execution, excluding queue time. The backend must cooperate
    with async cancellation; cancelling a coroutine cannot forcibly stop a thread.
    The caller owns the backend/client and must close it after this context exits.
    """
    if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    batch = tuple(requests)
    if len({request.id for request in batch}) != len(batch):
        raise ValueError("rollout IDs must be unique")
    workers: set[asyncio.Task[RolloutResult[Output]]] = set()

    logger.info("Executing rollouts count=%d concurrency=%d", len(batch), concurrency)
    try:
        yield _results(iter(batch), run, concurrency, workers)
    finally:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        logger.info("Rollout execution closed count=%d", len(batch))
