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
    outputs: list[Any] = field(default_factory=list)
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    result: asyncio.Future[list[Any]] = field(
        default_factory=lambda: asyncio.get_running_loop().create_future()
    )


class Shard:
    """Serialize launches across intersecting shards. Disjoint replicas run independently."""

    def __init__(self) -> None:
        self._pending: dict[Key, deque[_Batch]] = defaultdict(deque)
        self._numbers = count(1)
        self._lock = asyncio.Lock()
        self._completed: dict[tuple[int, Key, int], str | None] = {}

    def configure(self, replicas: set[tuple[int, ...]]) -> None:
        # A device has a single queue. Two intersecting shards cannot choose
        # their launch orders independently, even if their first ranks differ.
        members = {current().world.rank}
        while True:
            before = len(members)
            for ranks in replicas:
                if not members.isdisjoint(ranks):
                    members.update(ranks)
            if len(members) == before:
                self._leader = min(members)
                return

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
                    await rt.peers.request(
                        self._leader, "order", spec, rt.world.rank, batch.number
                    )
                    batch.result.set_result(batch.outputs)
                except Exception as e:
                    batch.result.set_exception(e)

            rt.peers.start(propose())
        try:
            return (await asyncio.shield(batch.result))[index]
        except asyncio.CancelledError:
            await asyncio.shield(batch.result)
            raise

    async def order(self, spec: Key, rank: int, number: int) -> None:
        """A launch can consume batches whose announcements are still in transit."""
        rt = current()
        replicas = rt.world.topology[spec[0]].replicas
        ranks = next(group for group in replicas if rank in group)
        request = (rank, spec, number)
        async with self._lock:
            while request not in self._completed:
                replies = await asyncio.gather(
                    *(rt.peers.request(i, "launch", spec) for i in ranks)
                )
                # Every participating caller observes failures on any peer,
                # including a peer with no inputs. Keep tensors local.
                error = next((err for _, err in replies if err), None)
                for i, (n, _) in zip(ranks, replies, strict=True):
                    if n:
                        self._completed[i, spec, n] = error
            if error := self._completed.pop(request):
                raise RuntimeError(error)

    async def launch(self, spec: Key) -> tuple[int, str | None]:
        rt = current()
        name, method, key = spec
        actor = rt.actors[name]
        fn, _ = getattr(type(actor), method).__fc2_sharded__
        pending = self._pending[spec]
        batch = pending.popleft() if pending else None
        if batch:
            batch.ready.set()
        rows = batch.rows if batch else []
        try:
            with rt.call(actor):
                results = await rt.queue.submit(fn, actor, key, rows)
            if len(results) != len(rows):
                raise RuntimeError(
                    f"{name}.{method} returned {len(results)} outputs for {len(rows)} inputs"
                )
        except Exception as e:
            return (
                batch.number if batch else 0
            ), f"Rank {rt.world.rank} {name}.{method} failed: {type(e).__name__}: {e}"
        if batch:
            batch.outputs = results
            return batch.number, None
        return 0, None
