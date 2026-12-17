"""Single-stream device queue. The caller thread launches ops while a background thread drives asyncio."""

import asyncio
import functools
import itertools
import math
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import torch

POLL_INTERVAL = 0.001  # seconds between checks for a completed host copy
WINDOW = 2  # device operations the host may be ahead of the GPU


class _Request(NamedTuple):
    order: int  # arrival number across every queue
    payload: Any
    future: asyncio.Future[Any]


@dataclass(eq=False)
class _Queue:
    fn: Callable[[list[Any]], list[Any]]
    limit: int
    pending: deque[_Request] = field(default_factory=deque)
    deadline: float | None = None  # set when the device first considers this batch


def _call_each(calls: list[Callable[[], Any]]) -> list[Any]:
    return [call() for call in calls]


class DeviceQueue:
    """Private to one run. All CUDA launches share the caller's current stream."""

    def __init__(self, device: torch.device, batch_wait_seconds: float) -> None:
        self.device = device
        self._stream = (
            torch.cuda.current_stream(device) if device.type == "cuda" else None
        )
        self._batch_wait = batch_wait_seconds
        self._cv = threading.Condition()  # guards what the device thread waits on
        self._waiting: set[_Queue] = set()  # the queues that hold requests
        self._order = itertools.count()
        self.batches: dict[tuple[Any, ...], Callable[[Any], asyncio.Future[Any]]] = {}
        # The last operations launched, for the throttle.
        self._events: deque[torch.cuda.Event] = deque(maxlen=WINDOW)
        self._oneoff: Callable[[Callable[[], Any]], Awaitable[Any]] = self.batched(
            _call_each, limit=1
        )
        self._outbox: list[tuple[_Queue, _Request]] = []  # loop thread only
        self._finished = False  # the loop thread has ended
        self._stopped = False  # the device thread has failed
        self._failure: BaseException | None = None
        self._outstanding: set[asyncio.Future[Any]] = set()  # loop thread only

    def run[T](self, main: Coroutine[Any, Any, T]) -> T:
        """Run `main` on the loop and serve its device operations from the calling thread.

        Cancel unfinished children before returning or raising to the caller.
        A failure of the device thread also cancels all pending device requests.
        """
        loop = asyncio.new_event_loop()
        task = self._main = loop.create_task(self._root(main))
        thread = threading.Thread(
            target=self._run_loop, args=(loop,), name="runtime-loop", daemon=True
        )
        thread.start()
        try:
            self._serve(loop)
        except BaseException as error:
            with self._cv:
                self._stopped = True  # whatever main still asks of the device raises
            loop.call_soon_threadsafe(self._fail, error)
            raise
        finally:
            thread.join()
            loop.close()

        if self._failure is not None:
            raise self._failure
        return task.result()

    def batched[Req, Res](
        self, fn: Callable[[list[Req]], list[Res]], limit: int
    ) -> Callable[[Req], asyncio.Future[Res]]:
        """Declare a batched device operation with its own first-in-first-out queue.

        Calling the returned function on the loop posts one request and returns the
        future of its result. `fn` runs on the device thread with at most `limit`
        requests in arrival order and returns one result per request. The future
        resolves when `fn` returns; an exception from `fn` goes to every request of
        that batch.
        """
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit}")
        queue = _Queue(fn, limit)

        def post(request: Req) -> asyncio.Future[Res]:
            if self._stopped:
                raise RuntimeError(
                    "The device thread has stopped; no device operation can run."
                )
            loop = asyncio.get_running_loop()
            future = loop.create_future()
            if not self._outbox:
                loop.call_soon(self._publish)
            item = _Request(next(self._order), request, future)
            self._outstanding.add(future)
            future.add_done_callback(functools.partial(self._retire, queue, item))
            self._outbox.append((queue, item))
            return future

        return post

    def _retire(
        self, queue: _Queue, item: _Request, future: asyncio.Future[Any]
    ) -> None:
        self._outstanding.discard(future)
        if future.cancelled():
            # A cancelled request must not hold a batch slot until the timeout.
            with self._cv:
                try:
                    queue.pending.remove(item)
                except ValueError:
                    return  # already taken for launch or skipped by _publish
                if not queue.pending:
                    self._waiting.remove(queue)
                    queue.deadline = None

    def _publish(self) -> None:
        # Make calls from the same set of ready tasks visible together. Even
        # a zero timeout cannot split a training microbatch between such posts.
        with self._cv:
            for queue, request in self._outbox:
                if request.future.cancelled():
                    continue
                queue.pending.append(request)
                self._waiting.add(queue)
            self._outbox.clear()
            self._cv.notify()

    async def submit[**P, T](
        self, fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs
    ) -> T:
        """Run `fn(*args, **kwargs)` on the device thread as an operation of its own.

        For anything that touches module or optimizer state. One-off operations are
        always ready and run in arrival order.
        """
        return await self._oneoff(functools.partial(fn, *args, **kwargs))

    # ------------------------------- Device thread ------------------------------ #

    def _serve(self, loop: asyncio.AbstractEventLoop) -> None:
        while (taken := self._next()) is not None:
            queue, batch = taken
            batch = [request for request in batch if not request.future.cancelled()]
            if batch:
                self._launch(loop, queue, batch)
            del taken, batch  # release payloads while waiting for the next op

    def _next(self) -> tuple[_Queue, list[_Request]] | None:
        """Block until the take rule yields a batch; None once the loop has ended."""
        if len(self._events) == WINDOW:
            self._events[0].synchronize()  # throttle: WINDOW operations unfinished
        with self._cv:
            while not self._finished:
                now = time.monotonic()
                ready: _Queue | None = None
                deadline = math.inf
                for queue in self._waiting:
                    # A remainder gets a fresh window after its previous launch.
                    # Other queues keep aging even while full batches run.
                    if queue.deadline is None:
                        queue.deadline = now + self._batch_wait
                    if len(queue.pending) < queue.limit and queue.deadline > now:
                        deadline = min(deadline, queue.deadline)
                    elif (
                        ready is None or queue.pending[0].order < ready.pending[0].order
                    ):
                        ready = queue
                if ready is None:
                    self._cv.wait(deadline - now if self._waiting else None)
                    continue
                count = min(ready.limit, len(ready.pending))
                batch = [ready.pending.popleft() for _ in range(count)]
                ready.deadline = None
                if not ready.pending:
                    self._waiting.remove(ready)
                return ready, batch
        return None

    def _launch(
        self, loop: asyncio.AbstractEventLoop, queue: _Queue, batch: list[_Request]
    ) -> None:
        results: list[Any] = []
        error: Exception | None = None
        try:
            results = queue.fn([request.payload for request in batch])
            if len(results) != len(batch):
                raise RuntimeError(
                    f"{queue.fn} returned {len(results)} results for {len(batch)} requests"
                )
            if self._stream is not None:
                event = torch.cuda.Event()
                event.record()
                self._events.append(event)
        except Exception as e:  # the operation's own failure belongs to its requests
            error = e
        # Resolve at launch: the results are device tensors, valid in any later operation.
        loop.call_soon_threadsafe(self._deliver, batch, results, error)

    # -------------------------------- Loop thread ------------------------------- #

    def _run_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        try:
            if self._stream is not None:
                torch.cuda.set_device(self.device)
                torch.cuda.set_stream(self._stream)
                loop.set_default_executor(
                    ThreadPoolExecutor(
                        thread_name_prefix="fc2-io",
                        initializer=functools.partial(
                            torch.cuda.set_device, self.device
                        ),
                    )
                )
            loop.run_until_complete(self._main)
        except BaseException as error:
            # Setup can fail before the first iteration. Always wake the device
            # thread, and preserve a prior failure that cancelled the main task.
            if self._failure is None:
                self._failure = error
        finally:
            with self._cv:
                self._finished = True
                self._cv.notify()

    async def _root[T](self, main: Coroutine[Any, Any, T]) -> T:
        try:
            return await main
        finally:  # what asyncio.run does on the way out
            loop = asyncio.get_running_loop()
            leftover = asyncio.all_tasks() - {asyncio.current_task()}
            for task in leftover:
                task.cancel()
            await asyncio.gather(*leftover, return_exceptions=True)
            await loop.shutdown_asyncgens()
            await loop.shutdown_default_executor()

    def _deliver(
        self, batch: list[_Request], results: list[Any], error: Exception | None
    ) -> None:
        for index, request in enumerate(batch):
            if request.future.done():  # cancelled while its batch ran
                continue
            if error is None:
                request.future.set_result(results[index])
            else:
                request.future.set_exception(error)

    def _fail(self, error: BaseException) -> None:
        """The run cannot go on: cancel `main` once, and have `run` raise `error`."""
        if self._failure is None:
            self._failure = error
            self._main.cancel()
            for future in self._outstanding:
                future.cancel()


async def host(tensor: torch.Tensor) -> torch.Tensor:
    """Read a detached value back without synchronizing the asyncio thread."""
    tensor = tensor.detach()
    if not tensor.is_cuda:
        return tensor.cpu()
    target = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
    target.copy_(tensor, non_blocking=True)
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(tensor.device))
    while not event.query():
        await asyncio.sleep(POLL_INTERVAL)
    return target


def upload(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Start copying a host tensor to `device` and return the device tensor at once."""
    if device.type == "cuda" and tensor.is_cpu and not tensor.is_pinned():
        tensor = tensor.pin_memory()  # a pageable source would block until the copy ran
    return tensor.to(device, non_blocking=device.type == "cuda")
