"""Bounded coroutine fan-out for cheap iterables such as row indices."""

import asyncio
from collections.abc import Awaitable, Callable, Iterable


async def for_each[T](
    fn: Callable[[T], Awaitable[None]], items: Iterable[T], *, limit: int
) -> None:
    """Share a cursor on the loop. Put blocking reads inside fn via to_thread."""
    if limit < 1:
        raise ValueError("Concurrency limit must be positive")
    cursor = iter(items)

    async def worker() -> None:
        for item in cursor:
            await fn(item)

    async with asyncio.TaskGroup() as tasks:
        for _ in range(limit):
            tasks.create_task(worker())
