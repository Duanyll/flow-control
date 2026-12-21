"""One rank orders everything that several ranks must see in the same sequence."""

import asyncio
import time
from collections import defaultdict, deque
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from functools import partial
from itertools import count
from typing import Any

from torch import Tensor

from .actors import Actor, current, require_entry
from .peers import settled
from .row import map_tensors
from .telemetry import Label, active
from .world import Ranks

type Key = tuple[str, str, Hashable]


def _host_value(tensor: Tensor) -> Tensor:
    if tensor.requires_grad or not tensor.is_cpu:
        raise ValueError(
            "Collective values must be CPU tensors without gradients. Use await host(t) first."
        )
    return tensor


@dataclass
class _Batch:
    number: int
    rows: list[Any] = field(default_factory=list)
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    arrivals: list[float] | None = None
    proposed: float | None = None
    result: asyncio.Future[list[Any]] = field(
        default_factory=lambda: asyncio.get_running_loop().create_future()
    )


def _settle(batch: _Batch | None, launched: asyncio.Future[list[Any]]) -> None:
    # Read the outcome even for a member that joined with no rows of its own.
    error = None if launched.cancelled() else launched.exception()
    if batch is None or batch.result.done():
        return
    if launched.cancelled():
        batch.result.cancel()
    elif error is not None:
        batch.result.set_exception(error)
    else:
        batch.result.set_result(launched.result())


type _Then = Callable[[], None]


class Control:
    """Ranks post to the hub. It writes each outcome to every recipient in one step.

    A recipient acts on a message before it reads the next one, so any two ranks
    enqueue the device operations they share in the same relative order. Inputs,
    outputs and autograd graphs stay local.
    """

    def __init__(self) -> None:
        self._numbers = count(1)
        self._waiting: dict[int, tuple[asyncio.Future[list[Any]], _Then | None]] = {}
        self._listeners: dict[Hashable, Callable[[Any], object]] = {}
        self._pending: dict[Key, deque[_Batch]] = defaultdict(deque)
        # Hub state
        self._joining: dict[
            tuple[Hashable, Ranks], dict[int, deque[tuple[int, Any, Any]]]
        ] = defaultdict(lambda: defaultdict(deque))
        self._launches: dict[int, tuple[Ranks, dict[int, int], asyncio.Future]] = {}
        self._locks: dict[tuple[Ranks, Key], asyncio.Lock] = defaultdict(asyncio.Lock)
        self._completed: set[tuple[int, Key, int]] = set()

    def open(self) -> None:
        rt = current()
        self._loop = asyncio.get_running_loop()
        self._hub = rt.world.ranks[0]
        rt.peers.handlers.update(
            contribute=self._contribute,
            result=self._result,
            order=self._order,
            launch=self._launch,
            launched=self._launched,
        )

    # --------------------------------- Exchanges -------------------------------- #

    async def gather(
        self,
        channel: Hashable,
        ranks: Ranks,
        tag: Any,
        value: Any = None,
        *,
        then: _Then | None = None,
        audience: Ranks | None = None,
        bounded: bool = True,
    ) -> list[Any]:
        """The oldest waiting call of each of `ranks` on a channel forms one round.

        Returns every value in rank order. Raises on all of them when their tags
        differ. `then` runs at the round's place in the hub's order. `audience`
        names every rank that hears the outcome, by its listener if it made no
        call. Values must be on the host.

        Only an entry program makes these calls, and it cannot take one back.
        Cancellation waits for the round, including the synchronous `then`.
        Use `ordered` when the caller must wait for work enqueued by `then`.
        A `bounded` call that outlasts `collective_timeout_seconds` ends the job.
        """
        require_entry(f"{tag!r} on {channel!r}")
        rt = current()
        me = rt.world.rank
        try:
            if value is not None:
                value = map_tensors(value, _host_value)
            if len(ranks) == 1 and audience is None:
                if then is not None:
                    then()
                return [value]
            call = next(self._numbers)
            future = self._loop.create_future()
            self._waiting[call] = future, then
            rt.peers.post(
                self._hub, "contribute", channel, ranks, audience, me, call, tag, value
            )
        except Exception as error:
            # A local validation or encoding failure would skip this round on one rank.
            rt.world.abort_distributed(error)
            raise
        limit = rt.collective_timeout_seconds
        if bounded and limit is not None and not future.done():
            # Not an exception: a caller that caught it would have left the round.
            late = TimeoutError(
                f"Rank {me} waited {limit:g} s for the other ranks to make the call "
                f"{tag!r} on {channel!r}"
            )
            timer = self._loop.call_later(limit, rt.world.abort_distributed, late)
            future.add_done_callback(lambda _: timer.cancel())
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            await settled(future)  # the other ranks are waiting for this one
            raise

    async def ordered[T](
        self,
        channel: Hashable,
        ranks: Ranks,
        tag: Any,
        start: Callable[[], asyncio.Future[T]],
        *,
        audience: Ranks | None = None,
    ) -> T:
        """Enqueue at the round's position and finish before releasing the caller."""
        launched: list[asyncio.Future[T]] = []
        try:
            await self.gather(
                channel,
                ranks,
                tag,
                then=lambda: launched.append(start()),
                audience=audience,
            )
            return await asyncio.shield(launched[0])
        except asyncio.CancelledError:
            # Even cancellation during gather waits for the launch or a tag mismatch.
            if launched:
                await settled(launched[0])
            raise

    def gather_sync(
        self, channel: Hashable, ranks: Ranks, tag: Any, value: Any = None
    ) -> list[Any]:
        """For device methods. The loop never waits for the device thread."""
        return asyncio.run_coroutine_threadsafe(
            self.gather(channel, ranks, tag, value), self._loop
        ).result()

    def listen(self, channel: Hashable, heard: Callable[[Any], object]) -> None:
        """Call `heard(tag)` for each round a rank did not join, in the hub's order."""
        self._listeners[channel] = heard

    def _contribute(
        self,
        channel: Hashable,
        ranks: Ranks,
        audience: Ranks | None,
        rank: int,
        call: int,
        tag: Any,
        value: Any,
    ) -> None:
        peers = current().peers
        joining = self._joining[channel, ranks]
        joining[rank].append((call, tag, value))
        if not all(joining[i] for i in ranks):
            return
        calls, tags, values = zip(*(joining[i].popleft() for i in ranks), strict=True)
        if all(other == tag for other in tags):
            outcome = True, tag, list(values)
        else:
            made = dict(zip(ranks, tags, strict=True))
            outcome = False, f"Ranks made different calls on {channel!r}: {made}", []
        mine = dict(zip(ranks, calls, strict=True))
        for i in audience or ranks:
            peers.post(i, "result", channel, mine.get(i), *outcome)

    def _result(
        self, channel: Hashable, call: int | None, ok: bool, tag: Any, values: list[Any]
    ) -> None:
        future, then = self._waiting.pop(call, (None, None))
        if ok and then is not None:
            then()
        elif ok and call is None and (heard := self._listeners.get(channel)):
            heard(tag)
        if future is None:  # this rank only listens
            return
        if ok:
            future.set_result(values)
        else:
            future.set_exception(RuntimeError(tag))

    # ----------------------------- Sharded launches ----------------------------- #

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
        recorder = active.get()
        if recorder:
            window = recorder.loop
            label = Label("sharded", actor.name, method, size)
            window.stats[label].counts["submitted"] += 1
            if window.timing:
                if batch.arrivals is None:
                    batch.arrivals = []
                batch.arrivals.append(time.monotonic())
        if len(batch.rows) == size:
            batch.ready.set()
        if index == 0:
            # Announce the batch even if this caller disappears.
            rt.peers.start(self._propose(spec, batch))
        # A cancelled caller leaves its row in the batch its peers will join.
        try:
            return (await asyncio.shield(batch.result))[index]
        except asyncio.CancelledError:
            if recorder:
                recorder.loop.stats[Label("sharded", actor.name, method, size)].counts[
                    "cancelled"
                ] += 1
            raise

    async def _propose(self, spec: Key, batch: _Batch) -> None:
        rt = current()
        try:
            if not batch.ready.is_set() and rt.batch_wait_seconds:
                try:
                    async with asyncio.timeout(rt.batch_wait_seconds):
                        await batch.ready.wait()
                except TimeoutError:
                    pass
            if batch.arrivals is not None:
                batch.proposed = time.monotonic()
            await rt.peers.request(
                self._hub, "order", spec, rt.world.rank, batch.number
            )
        except Exception as e:
            if not batch.result.done():
                batch.result.set_exception(e)

    async def _order(self, spec: Key, rank: int, number: int) -> None:
        """A launch can consume batches whose announcements are still in transit."""
        rt = current()
        replica = rt.world.topology[spec[0]].replica(rank)
        request = (rank, spec, number)
        async with self._locks[replica, spec]:
            while request not in self._completed:
                launch = next(self._numbers)
                consumed: asyncio.Future[list[int]] = self._loop.create_future()
                self._launches[launch] = replica, {}, consumed
                for i in replica:
                    rt.peers.post(i, "launch", launch, spec)
                for i, n in zip(replica, await consumed, strict=True):
                    if n:
                        self._completed.add((i, spec, n))
            self._completed.remove(request)

    def _launch(self, launch: int, spec: Key) -> None:
        """Every member enters once, in the hub's order, with its own rows or none."""
        rt = current()
        name, method, key = spec
        actor = rt.actors[name]
        fn, limit = getattr(type(actor), method).__fc2_sharded__
        pending = self._pending[spec]
        batch = pending.popleft() if pending else None
        if batch:
            batch.ready.set()
        if recorder := active.get():
            size = getattr(actor, limit) if isinstance(limit, str) else limit
            stats = recorder.loop.take(
                Label("sharded", name, method, size),
                len(batch.rows) if batch else 0,
                batch.arrivals if batch else None,
            )
            if batch and batch.proposed is not None:
                stats.elapsed("align_us", time.monotonic() - batch.proposed)
        launched = rt.queue.submit(fn, actor, key, batch.rows if batch else [])
        launched.add_done_callback(partial(_settle, batch))
        rt.peers.post(
            self._hub, "launched", launch, rt.world.rank, batch.number if batch else 0
        )

    def _launched(self, launch: int, rank: int, number: int) -> None:
        replica, numbers, consumed = self._launches[launch]
        numbers[rank] = number
        if len(numbers) == len(replica):
            del self._launches[launch]
            consumed.set_result([numbers[i] for i in replica])
