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

import torch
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
from flow_control.fc2.runtime.device import OpRejected


class Member(Actor):
    type: Literal["member"] = "member"
    _started: int = PrivateAttr(default=0)

    @op.spmd
    def step(self) -> None:
        if self.use == "sample":
            raise RuntimeError("Cannot train in a sampling placement")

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


class WrongUse(Entry):
    policy: ActorName[Member] = Binding("policy", Member)
    queued: bool

    async def main(self) -> None:
        rt = current()
        if self.queued:
            # Both calls pass the local check. The hub orders the switch
            # before the step, so the device must catch the mismatch.
            await asyncio.gather(
                rt.switch("draw"), self.policy.get().step(), return_exceptions=True
            )
            return
        # Rank 0 has joined the round before the switch. Rank 1 must not
        # recover locally and let its next step match rank 0's first step.
        if rt.world.rank == 0:
            step = asyncio.create_task(self.policy.get().step())
            await asyncio.sleep(0)
            await rt.switch("draw")
            await step
        else:
            await rt.switch("draw")
            try:
                await self.policy.get().step()
            except RuntimeError:
                raise AssertionError("SPMD placement error was recoverable") from None


class BadSwitch(Entry):
    async def main(self) -> None:
        rt = current()
        try:
            await rt.switch("missing" if rt.world.rank else "default")
        except ValueError:
            # A local rejection would let this later call match rank 0's first.
            await rt.switch("default")


@op.world
def check_world(values: list) -> None:
    if current().world.rank == 0:
        # A rejection reaches the confirmation task through its future.
        # A passive rank has no entry to notice that task failed.
        raise OpRejected("Failure on passive hub")


class BadWorld(Entry):
    async def main(self) -> None:
        rt = current()
        if rt.world.entries.size == 1:
            await check_world([])
            return
        try:
            await check_world([torch.ones(1)] if not rt.world.rank else [])
        except TypeError:
            raise AssertionError("An entry skipped the world operation") from None


class BadGather(Entry):
    async def main(self) -> None:
        rt = current()
        value = torch.ones(1, requires_grad=rt.world.rank == 0)
        try:
            await rt.world.entries.gather("bad", {"nested": [value]})
        except ValueError:
            raise AssertionError("A rank left the round") from None


class Shard(Actor):
    @op.batch(limit=1, sharded=True)
    def exchange(self, sender: int, xs: list[int]) -> list[int]:
        # A receiver with no local requests must never skip the collective
        # and let its peer match a later launch.
        if self.use != ("train" if current().world.rank == sender else "sample"):
            raise RuntimeError("Receiver must be awake for sampling")
        self.shard_gather(len(xs))
        return xs


class Sending(Entry):
    shard: ActorName[Shard] = Binding("shard", Shard)

    async def main(self) -> None:
        await self.shard.get().exchange(0, 1)


class Recorder(Actor):
    _seen: list[int] = PrivateAttr(default_factory=list)

    @op.batch(limit=2, sharded=True)
    def record(self, key: int, xs: list[int]) -> list[int]:
        if not self._seen and current().world.rank == 0:
            time.sleep(0.3)  # let rank 1 finish both launches
        self._seen.append(key)
        return xs

    def close(self) -> None:
        assert sorted(self._seen) == [1, 2], self._seen


class Leaving(Entry):
    recorder: ActorName[Recorder] = Binding("recorder", Recorder)

    async def main(self) -> None:
        calls = [asyncio.create_task(self.recorder.get().record(k, 1)) for k in (1, 2)]
        await asyncio.sleep(0)  # both partial batches submitted, neither announced
        for call in calls:
            call.cancel()
        await asyncio.wait(calls)
        assert all(call.cancelled() for call in calls)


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


def _wrong_use(queued: bool) -> None:
    Runtime(
        device="cpu",
        actors={"policy": Member()},
        entry=WrongUse(queued=queued),
        sharded=("policy",),
        placements={"draw": {"policy": "sample"} if queued else {}},
        collective_timeout_seconds=5,
    ).run()


def _bad_switch() -> None:
    Runtime(device="cpu", entry=BadSwitch(), collective_timeout_seconds=5).run()


def _bad_world(entries: tuple[int, ...] | None) -> None:
    Runtime(
        device="cpu",
        entry=BadWorld(),
        entry_ranks=entries,
        collective_timeout_seconds=5,
    ).run()


def _bad_gather() -> None:
    Runtime(device="cpu", entry=BadGather(), collective_timeout_seconds=5).run()


def _bad_shard() -> None:
    Runtime(
        device="cpu",
        actors={"shard": Shard()},
        entry=Sending(),
        entry_ranks=(0,),
        sharded=("shard",),
        placements={"fit": {"shard": "train"}},
        initial="fit",
        collective_timeout_seconds=5,
    ).run()


def _leaving() -> None:
    Runtime(
        device="cpu",
        actors={"recorder": Recorder()},
        entry=Leaving(),
        entry_ranks=(1,),
        sharded=("recorder",),
        batch_wait_seconds=0.3,
    ).run()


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


def test_spmd_rejection_ends_the_job() -> None:
    codes, errors = _ranks("wrong_use", 2, timeout=60)
    assert codes == [1, 1], errors
    assert "Actor 'policy' is not ready on rank 1" in errors[1], errors
    assert "Rank 1 left before the job agreed to exit" in errors[0], errors
    codes, errors = _ranks("queued_wrong_use", 2, timeout=60)
    assert codes == [1, 1], errors
    assert any(
        "RuntimeError: Cannot train in a sampling placement" in error
        for error in errors
    ), errors


def test_invalid_switch_cannot_skip_a_round() -> None:
    codes, errors = _ranks("bad_switch", 2, timeout=60)
    assert codes == [1, 1], errors
    assert "ValueError: Unknown placement 'missing'" in errors[1], errors


def test_passive_shard_cannot_reject_a_launch_locally() -> None:
    codes, errors = _ranks("bad_shard", 2, timeout=60)
    assert codes == [1, 1], errors
    assert "RuntimeError: Receiver must be awake for sampling" in errors[1], errors
    assert "Rank 1 left before the job agreed to exit" in errors[0], errors


def test_world_failure_ends_the_job() -> None:
    for scenario, message in (
        ("bad_arguments", "without tensors"),
        ("bad_world", "Failure on passive hub"),
    ):
        codes, errors = _ranks(scenario, 2, timeout=60)
        assert codes == [1, 1], errors
        assert message in errors[0], errors
        assert "Rank 0 left before the job agreed to exit" in errors[1], errors


def test_gather_rejects_grad_on_the_hub() -> None:
    codes, errors = _ranks("bad_gather", 2, timeout=60)
    assert codes == [1, 1], errors
    assert "CPU tensors without gradients" in errors[0], errors


def test_exit_waits_for_other_ranks_partial_batches() -> None:
    # On 6868521 the hub flushed before rank 1 proposed either batch.
    # It stopped after the first launch, silently dropping the second.
    codes, errors = _ranks("leaving", 2, timeout=60)
    assert codes == [0, 0], errors


if __name__ == "__main__":
    {
        "replicas": _replicas,
        "failing": _failing,
        "late": _late,
        "cancelling": _cancelling,
        "wrong_use": lambda: _wrong_use(False),
        "queued_wrong_use": lambda: _wrong_use(True),
        "bad_switch": _bad_switch,
        "bad_shard": _bad_shard,
        "bad_arguments": lambda: _bad_world(None),
        "bad_world": lambda: _bad_world((1,)),
        "bad_gather": _bad_gather,
        "leaving": _leaving,
    }[sys.argv[1]]()
