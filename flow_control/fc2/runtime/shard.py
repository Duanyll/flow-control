"""Only the order of sharded ops is shared. Inputs, outputs and graphs stay local."""

import asyncio
from collections import defaultdict, deque
from collections.abc import AsyncGenerator, Callable, Hashable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from itertools import count
from typing import Any

from .actors import Actor, current
from .device import OpRejected
from .world import Ranks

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
    """Serialize launches across intersecting shards. Disjoint replicas run independently."""

    def __init__(self) -> None:
        self._pending: dict[Key, deque[_Batch]] = defaultdict(deque)
        self._numbers = count(1)
        self._locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
        # Keep local rendezvous and enqueue in program order even if an entry
        # starts several SPMD calls. One-sided requests never take this lock.
        self.sequence = asyncio.Lock()
        self._posts: asyncio.Queue[Callable[[], None]] = asyncio.Queue()
        self._completed: set[tuple[int, Key, int]] = set()

    def configure(self) -> None:
        # Include whole meshes. Two disjoint SPMD groups can each span the
        # same two shards. Independent leaders could then insert the two
        # calls on opposite sides of a forward and form a dependency cycle.
        world = current().world
        members = {world.rank}
        sharded = False
        while True:
            before = len(members)
            for mesh in world.topology.values():
                if not members.isdisjoint(mesh.ranks):
                    members.update(mesh.ranks)
                    sharded |= len(mesh.replicas[0]) > 1
            if len(members) == before:
                # Without one-sided collectives, Gloo agreement suffices.
                self._members = members if sharded else {world.rank}
                self._leader = min(members)
                return

    @asynccontextmanager
    async def _reserve(self, ranks: Ranks) -> AsyncGenerator[None]:
        # Rank tuples are sorted by World.validate.
        async with AsyncExitStack() as held:
            for rank in ranks:
                await held.enter_async_context(self._locks[rank])
            yield

    async def spmd[T](self, ranks: Ranks, submit: Callable[[], asyncio.Future[T]]) -> T:
        """After CPU rendezvous, insert one local call per participant.

        One representative of each connected set of meshes asks its leader
        for a position in the launch order. Leaders only wait for enqueue.
        The caller owns its arguments, CUDA work and result.
        """
        rt = current()
        members = tuple(i for i in ranks if i in self._members)
        if len(members) == 1:
            return await submit()
        posted: asyncio.Future[asyncio.Future[T]] = (
            asyncio.get_running_loop().create_future()
        )
        self._posts.put_nowait(lambda: posted.set_result(submit()))
        if rt.world.rank == members[0]:
            await rt.peers.request(self._leader, "insert", members)
        return await (await posted)

    async def insert(self, ranks: Ranks) -> None:
        async with self._reserve(ranks):
            await asyncio.gather(*(current().peers.request(i, "post") for i in ranks))

    async def post(self) -> None:
        # Another rank can return from the Gloo rendezvous slightly earlier.
        enqueue = await self._posts.get()
        enqueue()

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
                except Exception as e:
                    if not batch.result.done():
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
        async with self._reserve(ranks):
            while request not in self._completed:
                replies = await asyncio.gather(
                    *(rt.peers.request(i, "launch", spec) for i in ranks)
                )
                for i, n in zip(ranks, replies, strict=True):
                    if n:
                        self._completed.add((i, spec, n))
            self._completed.remove(request)

    async def launch(self, spec: Key) -> int:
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
            results = await rt.queue.submit(fn, actor, key, rows)
        except OpRejected as error:
            if batch:
                batch.result.set_exception(error)
        else:
            if batch:
                batch.result.set_result(results)
        return batch.number if batch else 0
