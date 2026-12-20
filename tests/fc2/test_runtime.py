"""Exercise dispatch together with lifecycle, cancellation and actor identity."""

import asyncio
import threading
from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal

import pytest
import torch
from pydantic import PrivateAttr

from flow_control.fc2.runtime import (
    Actor,
    ActorName,
    Binding,
    Entry,
    Row,
    Runtime,
    current,
    op,
    rpc,
    switch,
)


class Probe(Actor):
    type: Literal["probe"] = "probe"
    _calls: list[tuple] = PrivateAttr(default_factory=list)

    def load(self) -> None:
        self._calls.append(("load", threading.get_ident()))

    def sleep(self) -> None:
        self._calls.append(("sleep",))

    def wake(self, use: str) -> None:
        self._calls.append(("wake", use))

    def close(self) -> None:
        self._calls.append(("close",))

    @op.batch(limit=2)
    def twice(self, mode: str, xs: list[int]) -> list[int]:
        self._calls.append((mode, *xs))
        assert threading.get_ident() == self._calls[0][1]
        return [2 * x for x in xs]

    def project(self, row: Row) -> tuple[Row]:
        return (row.pick("x"),)

    @rpc(inputs="project")
    async def sample(self, row: Row) -> int:
        assert "unrelated" not in row
        return await self.twice("x", row["x"])


@op.world
def record_world(values: Mapping[str, list[int]]) -> None:
    for name, items in values.items():
        actor = current().actors[name]
        assert isinstance(actor, Probe)
        assert threading.get_ident() == actor._calls[0][1]
        actor._calls.append((actor.use, items.pop()))


class Record(Entry):
    async def main(self) -> None:
        values = {"teacher": [5], "policy": [1]}
        await record_world(MappingProxyType(values))
        # Even the hub runs a snapshot. No caller-owned lists cross threads.
        assert values == {"teacher": [5], "policy": [1]}


def test_single_rank_world_operation_across_actors() -> None:
    rt = Runtime(
        device="cpu",
        actors={"policy": Probe(), "teacher": Probe()},
        entry=Record(),
        placements={"default": {"policy": "train", "teacher": "sample"}},
    )
    rt.run()
    policy, teacher = rt.actors.values()
    assert isinstance(policy, Probe) and isinstance(teacher, Probe)
    assert policy._calls[-2] == ("train", 1)
    assert teacher._calls[-2] == ("sample", 5)


class Program(Entry):
    policy: ActorName[Probe] = Binding("policy", Probe)

    async def main(self) -> None:
        a = self.policy.get()
        assert threading.get_ident() != a._calls[0][1]
        # A caller's unused activation must never leak into the inference method.
        activation = torch.ones((), requires_grad=True)
        assert await asyncio.gather(
            a.sample(Row(x=1, unrelated=activation)),
            a.twice("other", 3),
            current().invoke("policy", "sample", Row(x=2)),
        ) == [2, 6, 4]
        with pytest.raises(ValueError, match="autograd"):
            await a.sample(Row(x=activation))
        with pytest.raises(ValueError, match="exported"):
            await current().invoke("policy", "twice", "x", 1)

        await switch("rest")
        with pytest.raises(RuntimeError, match="policy"):
            await a.twice("x", 0)
        await switch("train")
        assert await a.twice("x", 4) == 8


def test_actor_identity_across_switches() -> None:
    # The Pydantic prototype reused one Python instance under both names,
    # so loading a policy silently mutated its teacher.
    decl = Probe()
    rt = Runtime(
        device="cpu",
        actors={"policy": decl, "teacher": decl},
        entry=Program(),
        initial="train",
        placements={"train": {"policy": "train"}, "rest": {"teacher": "sample"}},
    )
    rt.run()
    policy, teacher = rt.actors.values()
    assert isinstance(policy, Probe) and isinstance(teacher, Probe)
    assert policy is not teacher and not decl._calls
    assert policy._calls == [
        ("load", threading.get_ident()),
        ("wake", "train"),
        ("x", 1, 2),
        ("other", 3),
        ("sleep",),
        ("wake", "train"),
        ("x", 4),
        ("close",),
    ]
    assert teacher._calls == [
        ("load", threading.get_ident()),
        ("wake", "sample"),
        ("sleep",),
        ("close",),
    ]


class Broken(Entry):
    policy: ActorName[Probe] = Binding("policy", Probe)

    async def main(self) -> None:
        actor = self.policy.get()
        task = asyncio.create_task(actor.twice("cancel", 1))
        await asyncio.sleep(0)
        await asyncio.sleep(0)  # let the pending batch reach the device queue
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # An abandoned request used to take the first slot of the next batch.
        await asyncio.gather(actor.twice("cancel", 2), actor.twice("cancel", 3))
        # A switch can overtake a partial batch. Reject it before the method
        # touches a sleeping actor, and keep the entry alive.
        late = asyncio.create_task(actor.twice("late", 4))
        await asyncio.sleep(0)
        await switch("idle")
        with pytest.raises(RuntimeError, match="not ready"):
            await late
        raise ValueError("abort")


def test_cancelled_batch_cannot_outlive_actor() -> None:
    # Only the two live requests may reach the device before shutdown.
    rt = Runtime(
        device="cpu",
        actors={"policy": Probe()},
        entry=Broken(),
        batch_wait_seconds=0.2,
        placements={"idle": {}},
    )
    with pytest.raises(ValueError, match="abort"):
        rt.run()
    actor = rt.actors["policy"]
    assert isinstance(actor, Probe)
    assert actor._calls == [
        ("load", threading.get_ident()),
        ("wake", "default"),
        ("cancel", 2, 3),
        ("sleep",),
        ("close",),
    ]
