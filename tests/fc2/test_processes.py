"""Run each rank as its own process, so that a hang, an early exit and stderr are visible."""

import asyncio
import os
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from typing import Literal

from pydantic import PrivateAttr

from flow_control.fc2.runtime import (
    Actor,
    ActorName,
    Binding,
    Entry,
    Mesh,
    Runtime,
    current,
    op,
    rpc,
)


class Member(Actor):
    type: Literal["member"] = "member"
    _started: int = PrivateAttr(default=0)

    @op.batch(limit=2, sharded=True)
    def forward(self, key: int, xs: list[int]) -> list[tuple[int, int]]:
        if current().world.rank % 2:
            time.sleep(0.002)  # the other replica reaches the hub in between
        rows = self.shard_gather(len(xs))
        assert len(rows) == 2, rows
        return [(x, sum(rows)) for x in xs]

    @rpc
    async def slow(self) -> None:
        self._started += 1
        await asyncio.sleep(600)

    @rpc
    async def started(self) -> int:
        return self._started


class Replicas(Entry):
    policy: ActorName[Member] = Binding("policy", Member)

    async def main(self) -> None:
        member = self.policy.get()
        results = await asyncio.gather(*(member.forward(1, i) for i in range(24)))
        for i, (x, rows) in enumerate(results):
            assert x == i and 1 <= rows <= 4, results


class Failing(Entry):
    policy: ActorName[Member] = Binding("policy", Member)

    async def main(self) -> None:
        if current().world.rank == 0:
            await asyncio.sleep(600)
        pending = asyncio.ensure_future(self.policy.get().forward(2, 1))
        await asyncio.sleep(0)
        assert not pending.done()
        raise ValueError("boom")


class Late(Entry):
    async def main(self) -> None:
        if current().world.rank:
            await asyncio.sleep(600)  # never makes the call
        await current().world.entries.barrier()


class Cancelling(Entry):
    async def main(self) -> None:
        rt = current()
        for i in range(300):
            call = asyncio.ensure_future(rt.invoke_on(1, "policy", "slow"))
            for _ in range(1 + i % 2):
                await asyncio.sleep(0)
            call.cancel()
            await asyncio.wait([call])
            assert call.cancelled()
        assert await rt.invoke_on(1, "policy", "started") <= 300


def _replicas() -> None:
    mesh = Mesh(ranks=(0, 1, 2, 3), shard=2)
    actors = {"policy": Member()}
    Runtime(
        device="cpu", actors=actors, entry=Replicas(), meshes={"policy": mesh}
    ).run()


def _failing() -> None:
    Runtime(
        device="cpu",
        actors={"policy": Member()},
        entry=Failing(),
        sharded=("policy",),
        batch_wait_seconds=30,
    ).run()


def _late() -> None:
    Runtime(device="cpu", entry=Late(), collective_timeout_seconds=2).run()


def _cancelling() -> None:
    Runtime(
        device="cpu",
        actors={"policy": Member()},
        entry=Cancelling(),
        entry_ranks=(0,),
        initial="serve",
        placements={"serve": {"policy": {"ranks": [1]}}},
    ).run()


def _ranks(scenario: str, size: int, timeout: float) -> tuple[list[int], list[str]]:
    """Exit code and stderr of every rank. A rank that outlives `timeout` fails the test."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with ExitStack() as files:
        logs = [files.enter_context(tempfile.TemporaryFile("w+")) for _ in range(size)]
        procs = [
            subprocess.Popen(
                [sys.executable, __file__, scenario],
                stderr=log,
                env=dict(
                    os.environ,
                    RANK=str(rank),
                    LOCAL_RANK=str(rank),
                    WORLD_SIZE=str(size),
                    LOCAL_WORLD_SIZE=str(size),
                    MASTER_ADDR="127.0.0.1",
                    MASTER_PORT=str(port),
                ),
            )
            for rank, log in enumerate(logs)
        ]
        deadline = time.monotonic() + timeout
        try:
            codes = [proc.wait(deadline - time.monotonic()) for proc in procs]
        finally:
            for proc in procs:
                if proc.poll() is None:
                    proc.kill()
        errors = []
        for log in logs:
            log.seek(0)
            errors.append(log.read())
    return codes, errors


def test_replicas_align_forwards_independently() -> None:
    # Two replicas of one actor shared the hub's rounds. A forward on ranks (0, 1)
    # could complete with a count from rank 2 and end the job with a bare KeyError.
    # Found by review of the hub-ordered control plane that followed f83183a.
    codes, errors = _ranks("replicas", 4, timeout=120)
    assert codes == [0, 0, 0, 0], errors


def test_failure_ends_every_rank() -> None:
    # On f83183a an entry that raised with a sharded call in flight never exited
    # and never printed its traceback. Its peers waited with it.
    codes, errors = _ranks("failing", 2, timeout=60)
    assert codes == [1, 1], errors
    assert "ValueError: boom" in errors[1]
    assert "Rank 1 left before the job agreed to exit" in errors[0]
    # A rank that outwaits collective_timeout_seconds for a call its peer never
    # makes ends the job the same way. It cannot catch the timeout and go on.
    codes, errors = _ranks("late", 2, timeout=60)
    assert codes == [1, 1], errors
    assert "TimeoutError: Rank 0 waited 2 s" in errors[0]


def test_cancelled_rpc_returns() -> None:
    # A cancel right behind its request stopped the handler before it ran.
    # No reply was sent and the caller waited forever. Found while giving
    # point-to-point calls cancellation after f83183a.
    codes, errors = _ranks("cancelling", 2, timeout=60)
    assert codes == [0, 0], errors


if __name__ == "__main__":
    {
        "replicas": _replicas,
        "failing": _failing,
        "late": _late,
        "cancelling": _cancelling,
    }[sys.argv[1]]()
