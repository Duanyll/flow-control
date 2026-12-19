"""Exercise the passive shard path with actual two-process Gloo collectives."""

import asyncio
import os
import socket

import pytest
import torch
import torch.distributed as dist
from pydantic import PrivateAttr
from torch import Tensor

from flow_control.fc2.runtime import (
    Actor,
    ActorName,
    Binding,
    Config,
    Entry,
    Row,
    Runtime,
    current,
    op,
    rpc,
)


class Worker(Actor):
    _total: int = 0
    _started: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)
    _resume: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)

    @rpc
    async def across_switch(self) -> int:
        self._started.set()
        await self._resume.wait()
        return await self.increment()

    @op
    def increment(self) -> int:
        self._total += 1
        return self._total

    @rpc
    async def started(self) -> None:
        await self._started.wait()

    @rpc
    async def resume(self) -> None:
        remote = current().actors["remote"]
        assert isinstance(remote, Worker)
        remote._resume.set()

    @rpc
    async def update(self) -> int:
        return await self.reduce(current().world.rank)

    @op.spmd
    def reduce(self, rank: int) -> int:
        # Use the same Gloo group as apply. A launch inversion on either
        # rank would pair this reduction with an unrelated sharded forward.
        value = torch.tensor([101, rank])
        dist.all_reduce(value, group=self.shard_group)
        assert value.tolist() == [202, 1]
        return rank

    @rpc
    async def add(self, n: int) -> int:
        self._total += n
        return self._total

    @op.batch(limit=2, sharded=True)
    def apply(self, key: int, xs: list[int]) -> list[int]:
        # A peer may have reached the placement boundary without a local request.
        value = torch.tensor([key, len(xs)])
        dist.all_reduce(value, group=self.shard_group)
        assert value.tolist()[0] == key * 2 and value[1] > 0
        return [key * x for x in xs]


class Program(Config):
    worker: ActorName[Worker] = Binding("remote", Worker)
    count: int

    @rpc(on="worker")
    async def run(self, x: Tensor) -> Row:
        assert current().world.rank == 1
        result = x + self.count
        return Row(a=result, b=result)


class Exercise(Entry):
    remote: Program = Program(count=7)
    policy: ActorName[Worker] = Binding("policy", Worker)

    async def main(self) -> None:
        rt = current()
        worker = self.policy.get()
        pending = None
        async with rt.placement("draw"):
            await rt.barrier()
            if not rt.world.rank:
                result = await self.remote.run(torch.arange(2))
                assert torch.equal(result["a"], result["b"])
                assert result["a"].tolist() == [7, 8]
                assert await rt.invoke_on(1, "policy", "add", 1) == 1
                assert await rt.broadcast("policy", "add", 2) == {0: 2, 1: 3}
                assert await worker.apply(3, 2) == 6
                # The remote coroutine waits for an RPC sent after the switch.
                # Draining RPCs in switch would deadlock here.
                pending = asyncio.create_task(
                    rt.invoke_on(1, "remote", "across_switch")
                )
                await rt.invoke_on(1, "remote", "started")
        await rt.barrier()
        if pending is not None:
            await rt.invoke_on(1, "policy", "resume")
            with pytest.raises(RuntimeError, match="not ready"):
                await pending
        keys = [1, 2, 1, 2] * 5
        if rt.world.rank:
            keys.reverse()
            keys.append(3)
        async with asyncio.TaskGroup() as tasks:
            calls = [tasks.create_task(worker.apply(k, i)) for i, k in enumerate(keys)]
            for _ in range(3):
                if rt.world.entries.size == 1:
                    # A passive worker can join SPMD via RPC while waiting for
                    # the next world decision on an independent control group.
                    assert await rt.broadcast("policy", "update") == {0: 0, 1: 1}
                else:
                    assert await worker.reduce(rt.world.rank) == rt.world.rank
        values = [task.result() for task in calls]
        assert values == [i * k for i, k in enumerate(keys)]


def _run(rank: int, port: int) -> None:
    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE="2",
        LOCAL_RANK=str(rank),
        LOCAL_WORLD_SIZE="2",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    # Repeat with rank 1 entirely driven by rank 0.
    for entries in (None, (0,)):
        Runtime(
            entry_ranks=entries,
            device="cpu",
            actors={"policy": Worker(), "remote": Worker()},
            entry=Exercise(),
            sharded=("policy",),
            initial="train",
            placements={
                "train": {"policy": "train"},
                "draw": {"policy": "sample", "remote": {"ranks": [1]}},
            },
        ).run()


def test_one_sided_sampling_and_interleaved_shard_keys() -> None:
    # A peer waiting in the control barrier must still service model collectives.
    # Per-rank FIFO order alone can send different variants into the same op.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch.multiprocessing.spawn(_run, args=(port,), nprocs=2)
