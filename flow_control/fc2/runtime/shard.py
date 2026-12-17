"""Only the order of sharded ops is shared. Inputs, outputs and graphs stay local."""

import asyncio
from collections import defaultdict, deque
from collections.abc import Hashable
from dataclasses import dataclass, field
from itertools import count
from typing import Any

from .actors import Actor, current

type Key = tuple[str, str, Hashable]


@dataclass
class _Batch:
    number: int
    rows: list[Any] = field(default_factory=list)
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    result: asyncio.Future[list[Any]] = field(
        default_factory=lambda: asyncio.get_running_loop().create_future()
    )


class Shard:
    """One ordered sequence of launches per mesh, including on otherwise idle ranks."""

    def __init__(self) -> None:
        self._pending: dict[Key, deque[_Batch]] = defaultdict(deque)
        self._numbers = count(1)
        self._lock = asyncio.Lock()
        self._served: dict[tuple[int, Key], int] = {}

    async def submit(self, actor: Actor, method: str, key: Hashable, item: Any) -> Any:
        rt = current()
        _, limit = getattr(type(actor), method).__fc2_sharded__
        size = getattr(actor, limit) if isinstance(limit, str) else limit
        spec = (actor.name, method, key)
        pending = self._pending[spec]
        if not pending or len(pending[-1].rows) == size:
            pending.append(_Batch(next(self._numbers)))
        batch = pending[-1]
        index = len(batch.rows)
        batch.rows.append(item)
        if len(batch.rows) == size:
            batch.ready.set()
        if index == 0:
            # Keep the collective alive even if this caller disappears.
            async def propose() -> None:
                try:
                    if not batch.ready.is_set() and rt.batch_wait_seconds:
                        try:
                            async with asyncio.timeout(rt.batch_wait_seconds):
                                await batch.ready.wait()
                        except TimeoutError:
                            pass
                    if not batch.result.done():
                        await rt.peers.request(
                            0, "order", spec, rt.world.rank, batch.number
                        )
                except Exception as e:
                    if not batch.result.done():
                        batch.result.set_exception(e)

            rt.peers.start(propose())
        return (await asyncio.shield(batch.result))[index]

    async def order(self, spec: Key, rank: int, number: int) -> None:
        """The first announcement pulls matching batches on every peer, once."""
        rt = current()
        async with self._lock:
            while self._served.get((rank, spec), 0) < number:
                served = await asyncio.gather(
                    *(rt.peers.request(i, "launch", spec) for i in range(rt.world.size))
                )
                for i, n in enumerate(served):
                    if n:
                        self._served[i, spec] = n

    async def launch(self, spec: Key) -> int:
        rt = current()
        name, method, key = spec
        actor = rt.actors[name]
        fn, _ = getattr(type(actor), method).__fc2_sharded__
        pending = self._pending[spec]
        batch = pending.popleft() if pending else None
        rows = batch.rows if batch else []
        try:
            with rt.call(actor):
                results = await rt.queue.submit(fn, actor, key, rows)
            if len(results) != len(rows):
                raise RuntimeError(
                    f"{name}.{method} returned {len(results)} outputs for {len(rows)} inputs"
                )
        except Exception as e:
            if batch:
                batch.result.set_exception(e)
            raise
        if batch:
            batch.result.set_result(results)
            batch.ready.set()
            return batch.number
        return 0
