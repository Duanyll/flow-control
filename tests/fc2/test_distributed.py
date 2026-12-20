"""Exercise the passive shard path with actual two-process Gloo collectives."""

import asyncio
import os
import socket
import threading
from types import MappingProxyType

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
    Mesh,
    Row,
    Runtime,
    current,
    op,
    rpc,
)


def _make_step():
    @op.spmd
    def step(self: Actor) -> None:
        raise AssertionError("Different methods were paired by qualname")

    return step


@op.world
def reduce_world(values: tuple[int, int], *, scale: int = 2) -> None:
    rt = current()
    assert threading.current_thread() is threading.main_thread()
    assert isinstance(values, tuple)
    value = torch.tensor(values, device=rt.queue.device) * scale
    dist.all_reduce(value)
    assert value.tolist() == [28, 44]


class WorldOnly(Entry):
    async def main(self) -> None:
        assert current().world.rank == 1
        await reduce_world((7, 11))


class Worker(Actor):
    left = _make_step()
    right = _make_step()
    _total: int = 0
    _started: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)
    _resume: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)

    @rpc
    async def call_collective(self, method: str) -> None:
        if method == "spmd":
            await self.reduce(1)
        elif method == "world":
            await reduce_world((7, 11))
        elif method == "switch":
            await current().switch("default")
        else:
            await current().world.entries.mean(7.0)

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

    @op.spmd
    def reduce(self, rank: int) -> int:
        # Use the same Gloo group as apply. A launch inversion on either
        # rank would pair this reduction with an unrelated sharded forward.
        assert self.shard_group is not None
        value = torch.tensor([101, rank])
        dist.all_reduce(value, group=self.shard_group)
        assert value.tolist() == [202, 1]
        return rank

    @rpc
    async def add(self, n: int) -> int:
        self._total += n
        return self._total

    @rpc
    async def sample(self, x: int) -> int:
        return await self.apply(3, x)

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

    async def _check_collectives(self) -> None:
        rt = current()
        worker = self.policy.get()
        entries = rt.world.entries
        with pytest.raises(RuntimeError, match="different calls"):
            await (worker.left() if entries.rank else worker.right())
        with pytest.raises(RuntimeError, match="different calls"):
            await reduce_world((7, 11), scale=True if entries.rank else 1)
        with pytest.raises(RuntimeError, match="different calls"):
            await (rt.switch("draw") if entries.rank else reduce_world((7, 11)))
        for method in ("mean", "spmd", "switch", "world"):
            with pytest.raises(RuntimeError, match="entry program"):
                await worker.call_collective(method)
        with pytest.raises(RuntimeError, match="different calls"):
            if entries.rank:
                await entries.gather("mean", 4.0)
            else:
                await entries.mean(2.0)
        parts = await entries.gather(
            "mean", MappingProxyType({"n": torch.tensor(entries.rank)})
        )
        assert [part["n"].item() for part in parts] == [0, 1]

    async def main(self) -> None:
        rt = current()
        worker = self.policy.get()
        pending = None
        entries = rt.world.entries
        if entries.size > 1:
            await self._check_collectives()
        async with rt.placement("draw"):
            if not rt.world.rank:
                if entries.size == 1:
                    for method in ("mean", "switch", "world"):
                        with pytest.raises(RuntimeError, match="entry program"):
                            await rt.invoke_on(1, "remote", "call_collective", method)
                    with pytest.raises(RuntimeError, match="run no entry"):
                        await rt.invoke_on(1, "remote", "call_collective", "spmd")
                result = await self.remote.run(torch.arange(2))
                assert torch.equal(result["a"], result["b"])
                assert result["a"].tolist() == [7, 8]
                assert await rt.invoke_on(1, "policy", "add", 1) == 1
                assert await worker.add(2) == 2  # the remote add left this copy alone
                # A single RPC can still initiate a whole sharded batch.
                assert await worker.sample(2) == 6
                assert await rt.invoke_on(1, "policy", "sample", 4) == 12
                # The remote coroutine waits for an RPC sent after the switch.
                # Draining RPCs in switch would deadlock here.
                pending = asyncio.create_task(
                    rt.invoke_on(1, "remote", "across_switch")
                )
                await rt.invoke_on(1, "remote", "started")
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
            # Same WORLD group as apply and reduce, even with only one entry.
            if entries.rank:
                await reduce_world(values=(7, 11), scale=2)
            else:
                await reduce_world((7, 11))
            # Every rank of the mesh makes an SPMD call from its own entry.
            for _ in range(3 if rt.world.entries.size > 1 else 0):
                assert await worker.reduce(rt.world.rank) == rt.world.rank
        values = [task.result() for task in calls]
        assert values == [i * k for i, k in enumerate(keys)]


class Blocking(Actor):
    _entered: threading.Event = PrivateAttr(default_factory=threading.Event)
    _release: threading.Event = PrivateAttr(default_factory=threading.Event)

    def _block(self) -> None:
        self._entered.set()
        assert self._release.wait(10)

    def wake(self, use: str) -> None:
        if use == "sample":
            self._block()

    @op.spmd
    def step(self) -> None:
        self._block()


@op.world
def block_world(name: str) -> None:
    actor = current().actors[name]
    assert isinstance(actor, Blocking)
    assert actor.use == "default"
    actor._block()


class Interrupted(Entry):
    policy: ActorName[Blocking] = Binding("policy", Blocking)

    async def main(self) -> None:
        rt = current()
        actor = self.policy.get()
        for call in (actor.step(), block_world("policy"), rt.switch("draw")):
            actor._entered.clear()
            actor._release.clear()
            task = asyncio.create_task(call)
            await asyncio.sleep(0)
            task.cancel()  # may still be waiting for the other entry
            assert await asyncio.to_thread(actor._entered.wait, 10)
            task.cancel()  # already inside the device method or wake
            await asyncio.sleep(0)
            assert not task.done()
            actor._release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        async with rt.placement("default"):
            pass
        assert actor.use == "sample"


def _run(rank: int, port: int) -> None:
    os.environ.update(
        RANK=str(rank),
        WORLD_SIZE="2",
        LOCAL_RANK=str(rank),
        LOCAL_WORLD_SIZE="2",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    # A passive hub with no actors still owns a device queue and joins WORLD.
    Runtime(
        device="cpu", entry=WorldOnly(), entry_ranks=(1,), collective_timeout_seconds=10
    ).run()
    # Repeat with rank 1 entirely driven by rank 0.
    for entries in (None, (0,)):
        Runtime(
            entry_ranks=entries,
            device="cpu",
            actors={"policy": Worker(), "remote": Worker()},
            entry=Exercise(),
            collective_timeout_seconds=10,
            sharded=("policy",),
            meshes={"remote": Mesh(ranks=(1,), shard=1)},
            initial="train",
            placements={
                "train": {"policy": "train"},
                "draw": {"policy": "sample", "remote": {"ranks": [1]}},
            },
        ).run()
    Runtime(
        device="cpu",
        actors={"policy": Blocking()},
        entry=Interrupted(),
        sharded=("policy",),
        placements={"draw": {"policy": "sample"}},
        collective_timeout_seconds=10,
    ).run()


def test_one_sided_sampling_and_interleaved_shard_keys() -> None:
    # A peer waiting for the others to switch must still service model collectives.
    # Per-rank FIFO order alone can send different variants into the same op.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch.multiprocessing.spawn(_run, args=(port,), nprocs=2)
