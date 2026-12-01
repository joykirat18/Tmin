"""Save each atomic result before delivering it; resume unfinished request IDs."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from terminal_agents_rl.rollout_execution import execute
from terminal_agents_rl.rollout_store import RolloutStore
from terminal_agents_rl.rollouts import RolloutResult


async def _save[Input, Output](
    store: RolloutStore[Input, Output], result: RolloutResult[Output]
) -> None:
    # Cancellation must not release the writer lock while the file thread still writes.
    saving = asyncio.create_task(asyncio.to_thread(store.save_result, result))
    cancelled = False
    while not saving.done():
        try:
            await asyncio.shield(saving)
        except asyncio.CancelledError:
            cancelled = True
    saving.result()
    if cancelled:
        raise asyncio.CancelledError


@asynccontextmanager
async def run_pending[Input, Output](
    store: RolloutStore[Input, Output],
    run: Callable[[Input], Awaitable[Output]],
    *,
    concurrency: int,
) -> AsyncIterator[AsyncIterator[RolloutResult[Output]]]:
    """Yield only durably saved outcomes. Failures are terminal; no automatic retries.

    Keep the store's context open around this context. Execution without a saved
    result may repeat after a crash: at-least-once, not exactly-once execution.
    """
    async with execute(store.pending_requests(), run, concurrency=concurrency) as results:

        async def persisted() -> AsyncIterator[RolloutResult[Output]]:
            async for result in results:
                await _save(store, result)
                yield result

        yield persisted()
