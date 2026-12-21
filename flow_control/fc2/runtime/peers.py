"""Private TCP links between the ranks of one job, found through the launcher's store."""

import asyncio
import json
import os
import secrets
import socket
import struct
from collections.abc import Callable, Coroutine, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from itertools import count
from typing import Any

import torch
from safetensors.torch import load, save

from .actors import current
from .device import host
from .operations import receive
from .row import Row
from .telemetry import detail


def _pack(x: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if isinstance(x, torch.Tensor):
        key = str(len(tensors))
        tensors[key] = x
        return ["tensor", key]
    if isinstance(x, Mapping):
        if not all(isinstance(k, str) for k in x):
            raise TypeError("Messages between ranks require string keys in mappings")
        return [
            "row" if isinstance(x, Row) else "dict",
            {k: _pack(v, tensors) for k, v in x.items()},
        ]
    if isinstance(x, (tuple, list)):
        return [
            "tuple" if isinstance(x, tuple) else "list",
            [_pack(v, tensors) for v in x],
        ]
    return x


def _seal(packed: Any, tensors: dict[str, torch.Tensor]) -> bytes:
    header = json.dumps(packed).encode()
    data = save(tensors) if tensors else b""
    return struct.pack("!IQ", len(header), len(data)) + header + data


def _snapshot(x: torch.Tensor) -> torch.Tensor:
    # Independent CPU copies also handle two views of one storage.
    return x.detach().clone(memory_format=torch.contiguous_format)


def _frame(value: Any) -> bytes:
    """Encode host values without yielding, so that posts keep their order."""
    tensors: dict[str, torch.Tensor] = {}
    packed = _pack(value, tensors)
    return _seal(packed, {k: _snapshot(x) for k, x in tensors.items()})


async def _encode(value: Any) -> bytes:
    tensors: dict[str, torch.Tensor] = {}
    packed = _pack(value, tensors)
    if not tensors:
        return _seal(packed, tensors)
    for key, x in tensors.items():
        tensors[key] = (await host(x)).contiguous() if x.is_cuda else _snapshot(x)
    return await asyncio.to_thread(_seal, packed, tensors)


async def _read(reader: asyncio.StreamReader) -> Any:
    h, b = struct.unpack("!IQ", await reader.readexactly(12))
    header = json.loads(await reader.readexactly(h))
    tensors = await asyncio.to_thread(load, await reader.readexactly(b)) if b else {}

    return _unpack(header, tensors)


def _unpack(header: Any, tensors: dict[str, torch.Tensor]) -> Any:
    def unpack(x: Any) -> Any:
        if not isinstance(x, list):
            return x
        kind, value = x
        if kind == "tensor":
            return tensors[value]
        if kind in ("row", "dict"):
            fields = {k: unpack(v) for k, v in value.items()}
            return Row(fields) if kind == "row" else fields
        items = [unpack(v) for v in value]
        return tuple(items) if kind == "tuple" else items

    return unpack(header)


def encode_arguments(args: tuple, kwargs: dict) -> str:
    """Compare a stable snapshot on the hub, including scalar and container types."""
    tensors: dict[str, torch.Tensor] = {}
    packed = _pack((args, kwargs), tensors)
    if tensors:
        raise TypeError("World operations take shared arguments without tensors")
    return json.dumps(packed, sort_keys=True, allow_nan=False)


def decode_arguments(payload: str) -> tuple[tuple, dict]:
    return _unpack(json.loads(payload), {})


async def settled(future: asyncio.Future[Any]) -> None:
    """Wait for an answer that is already on its way, through further cancellation."""
    while not future.done():
        with suppress(asyncio.CancelledError):
            await asyncio.wait([future])
    if not future.cancelled():
        future.exception()


@dataclass
class _Link:
    """Our connection to one peer. Its replies return here and match by call number."""

    writer: asyncio.StreamWriter
    replies: dict[int, asyncio.Future[tuple[bool, Any]]] = field(default_factory=dict)


class Peers:
    """`request` awaits a coroutine handler's reply. `post` reaches a plain
    handler in the order sent, and returns without waiting for it."""

    def __init__(self) -> None:
        self.tasks: set[asyncio.Task] = set()
        self.handlers: dict[str, Callable[..., Any]] = {"rpc": receive}
        self._token = secrets.token_bytes(32)
        self._links: dict[int, _Link] = {}
        self._readers: list[asyncio.Task] = []
        self._calls = count()
        self._server: asyncio.Server | None = None
        self._connected = asyncio.Event()

    def start[T](self, coro: Coroutine[Any, Any, T]) -> asyncio.Task[T]:
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def drain(self) -> None:
        while self.tasks:  # a peer may cancel the request we are serving
            await asyncio.gather(*self.tasks, return_exceptions=True)

    async def open(self) -> None:
        world = current().world
        if world.size == 1:
            return
        local = int(os.environ["LOCAL_WORLD_SIZE"]) == world.size
        address = "127.0.0.1" if local else socket.gethostbyname(socket.gethostname())
        self._server = await asyncio.start_server(self._accept, address, 0)
        endpoint = (*self._server.sockets[0].getsockname()[:2], self._token.hex())
        endpoints = await asyncio.to_thread(world.exchange, "peer", endpoint)
        await asyncio.gather(
            *(self._connect(i, *endpoints[i]) for i in world.ranks if i != world.rank)
        )
        self._connected.set()

    def close(self) -> None:
        if self._server is not None:
            self._server.close()
        for link in self._links.values():
            link.writer.close()

    def post(self, rank: int, method: str, *args: Any) -> None:
        if rank == current().world.rank:
            self.handlers[method](*args)
        else:
            self._links[rank].writer.write(_frame((None, method, args)))

    async def request(self, rank: int, method: str, *args: Any) -> Any:
        """Cancelling the caller cancels the handler and waits for it to unwind."""
        with (
            detail("rpc", args[0], args[1])
            if method == "rpc"
            else detail("control", name=method)
        ):
            return await self._request(rank, method, args)

    async def _request(self, rank: int, method: str, args: tuple) -> Any:
        if rank == current().world.rank:
            return await self.handlers[method](*args)
        link = self._links[rank]
        call = next(self._calls)
        frame = await _encode((call, method, args))
        reply = link.replies[call] = asyncio.get_running_loop().create_future()
        link.writer.write(frame)
        try:
            await link.writer.drain()
            ok, value = await asyncio.shield(reply)
        except asyncio.CancelledError:
            # The handler stops at its next await and its rank says so.
            link.writer.write(_frame((call, None, ())))
            await settled(reply)
            raise
        if not ok:
            raise RuntimeError(f"Rank {rank} {method} failed: {value}")
        return value

    async def _connect(self, rank: int, address: str, port: int, token: str) -> None:
        reader, writer = await asyncio.open_connection(address, port)
        writer.write(bytes.fromhex(token) + struct.pack("!I", current().world.rank))
        link = self._links[rank] = _Link(writer)
        self._readers.append(asyncio.create_task(self._answers(rank, reader, link)))

    async def _answers(
        self, rank: int, reader: asyncio.StreamReader, link: _Link
    ) -> None:
        try:
            while True:
                call, ok, value = await _read(reader)
                if (reply := link.replies.pop(call, None)) is not None:
                    reply.set_result((ok, value))
        except (ConnectionError, asyncio.IncompleteReadError):
            lost = ConnectionError(f"Rank {rank} closed its connection")
            for reply in link.replies.values():
                if not reply.done():
                    reply.set_exception(lost)
            link.replies.clear()

    async def _accept(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            hello = await reader.readexactly(len(self._token) + 4)
            if secrets.compare_digest(hello[:-4], self._token):
                await self._connected.wait()
                await self._receive(*struct.unpack("!I", hello[-4:]), reader, writer)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    async def _receive(
        self, peer: int, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        rt = current()
        calls: dict[int, asyncio.Task] = {}

        def finished(call: int, task: asyncio.Task) -> None:
            del calls[call]
            self.tasks.discard(task)
            if task.cancelled():  # perhaps before it ever ran
                writer.write(_frame((call, False, "cancelled")))

        try:
            while True:
                call, method, args = await _read(reader)
                if call is None:
                    self.handlers[method](*args)
                elif method is None:
                    if (task := calls.get(call)) is not None:
                        task.cancel()
                else:
                    task = calls[call] = asyncio.create_task(
                        self._answer(writer, call, method, args)
                    )
                    self.tasks.add(task)
                    task.add_done_callback(lambda task, call=call: finished(call, task))
        except (ConnectionError, asyncio.IncompleteReadError):
            # The hub hears every rank leave, and every rank hears the hub leave
            # after anything it sent. One early exit therefore ends the whole job.
            if rt.world.ranks[0] in (peer, rt.world.rank) and not rt.exiting:
                rt.world.abort_distributed(
                    ConnectionError(f"Rank {peer} left before the job agreed to exit")
                )
        except Exception as error:
            # A lost post would leave this rank out of the shared order.
            rt.world.abort_distributed(error)
            raise

    async def _answer(
        self, writer: asyncio.StreamWriter, call: int, method: str, args: tuple
    ) -> None:
        try:
            frame = await _encode((call, True, await self.handlers[method](*args)))
        except Exception as error:
            frame = _frame((call, False, f"{type(error).__name__}: {error}"))
        writer.write(frame)
        with suppress(ConnectionError):
            await writer.drain()
