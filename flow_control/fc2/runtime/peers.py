"""Private asyncio endpoints discovered through the torchrun control group."""

import asyncio
import json
import os
import secrets
import socket
import struct
from collections.abc import Coroutine
from typing import Any

import torch
import torch.distributed as dist
from safetensors.torch import load, save

from .actors import current
from .device import host
from .operations import receive
from .row import Row


async def _send(writer: asyncio.StreamWriter, value: Any) -> None:
    tensors: dict[str, torch.Tensor] = {}

    async def pack(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            key = str(len(tensors))
            # Independent CPU snapshots also handle two views of one storage.
            tensors[key] = (
                (await host(x)).contiguous()
                if x.is_cuda
                else x.detach().clone(memory_format=torch.contiguous_format)
            )
            return ["tensor", key]
        if isinstance(x, (Row, dict)):
            if not all(isinstance(k, str) for k in x):
                raise TypeError("RPC mappings require string keys")
            return [
                "row" if isinstance(x, Row) else "dict",
                {k: await pack(v) for k, v in x.items()},
            ]
        if isinstance(x, (tuple, list)):
            return [
                "tuple" if isinstance(x, tuple) else "list",
                [await pack(v) for v in x],
            ]
        return x

    header = json.dumps(await pack(value)).encode()
    data = await asyncio.to_thread(save, tensors) if tensors else b""
    writer.write(struct.pack("!IQ", len(header), len(data)) + header)
    writer.write(data)
    await writer.drain()


async def _read(reader: asyncio.StreamReader) -> Any:
    h, b = struct.unpack("!IQ", await reader.readexactly(12))
    header = json.loads(await reader.readexactly(h))
    tensors = await asyncio.to_thread(load, await reader.readexactly(b)) if b else {}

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


class Peers:
    def __init__(self) -> None:
        self.tasks: set[asyncio.Task] = set()
        self._addresses: list[Any] = []
        self._token = secrets.token_bytes(32)

    def start(self, coro: Coroutine) -> None:
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def drain(self) -> None:
        while self.tasks:
            await asyncio.gather(*self.tasks)

    async def serve(self) -> Any:
        rt = current()
        if rt.world.size == 1:
            return await rt.entry.main()
        local_size = int(os.environ["LOCAL_WORLD_SIZE"])
        address = (
            "127.0.0.1"
            if local_size == rt.world.size
            else socket.gethostbyname(socket.gethostname())
        )
        server = await asyncio.start_server(
            lambda r, w: self.start(self._handle(r, w)), address, 0
        )
        async with server:
            addr = server.sockets[0].getsockname()
            self._addresses = [None] * rt.world.size
            await asyncio.to_thread(
                dist.all_gather_object,
                self._addresses,
                (*addr, self._token),
                group=rt.world.control_group,
            )
            if rt.world.entries.rank < 0:
                return await rt.worker()
            result = await rt.entry.main()
            await self.drain()
            await rt.world.agree(("exit", None))
            return result

    async def request(self, rank: int, method: str, *args: Any) -> Any:
        if rank == current().world.rank:
            return await self._invoke(method, *args)
        address, port, token = self._addresses[rank]
        reader, writer = await asyncio.open_connection(address, port)
        try:
            writer.write(token)
            await _send(writer, (method, args))
            ok, value = await _read(reader)
            if not ok:
                raise RuntimeError(f"Rank {rank} {method} failed: {value}")
            return value
        finally:
            writer.close()
            await writer.wait_closed()

    async def _invoke(self, method: str, *args: Any) -> Any:
        shard = current().shard
        fn = {
            "rpc": receive,
            "order": shard.order,
            "launch": shard.launch,
            "insert": shard.insert,
            "post": shard.post,
        }[method]
        return await fn(*args)

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            if not secrets.compare_digest(
                await reader.readexactly(len(self._token)), self._token
            ):
                return
            method, args = await _read(reader)
            try:
                value = await self._invoke(method, *args)
                await _send(writer, (True, value))
            except Exception as exc:
                await _send(writer, (False, f"{type(exc).__name__}: {exc}"))
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
