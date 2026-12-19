"""A runtime owns one device queue, its resident actors and a single application loop."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager
from typing import Any, Literal, Self

import torch
from pydantic import Field, PrivateAttr, RootModel, field_validator, model_validator

from .actors import (
    Actor,
    ActorSpec,
    Config,
    Entry,
    EntrySpec,
    _current,
    check_bindings,
    current,
)
from .device import DeviceQueue
from .operations import _joined, dispatch
from .peers import Peers
from .shard import Shard
from .world import Mesh, Ranks, World


class Target(Config):
    use: str = "default"
    ranks: tuple[int, ...] = Field(min_length=1)


class Placement(RootModel[dict[str, str | Target]]):
    """Local target uses keyed by actor name. Omitted actors can sleep."""


class Runtime(Config):
    imports: tuple[str, ...] = ()
    actors: dict[str, ActorSpec] = Field(default_factory=dict)
    entry: EntrySpec
    device: Literal["cpu", "cuda", "auto"] = "auto"
    batch_wait_seconds: float = Field(default=0.001, ge=0, allow_inf_nan=False)
    placements: dict[str, Placement] = Field(default_factory=dict)
    initial: str | None = None
    sharded: tuple[str, ...] = ()
    meshes: dict[str, Mesh] = Field(default_factory=dict)
    entry_ranks: Ranks | None = None
    cpu_ranks: Ranks = ()

    _resources: AsyncExitStack = PrivateAttr()
    _world: World = PrivateAttr()
    _peers: Peers = PrivateAttr()
    _shard: Shard = PrivateAttr()
    _placement: str | None = PrivateAttr(default=None)
    _cursor: dict[str, int] = PrivateAttr(default_factory=dict)
    _queue: DeviceQueue | None = PrivateAttr(default=None)
    _loaded: list[Actor] = PrivateAttr(default_factory=list)
    _ready: dict[str, str] = PrivateAttr(default_factory=dict)
    _layouts: dict[str | None, dict[str, Target]] = PrivateAttr(default_factory=dict)
    _initialized: set[str] = PrivateAttr(default_factory=set)

    @field_validator("actors")
    @classmethod
    def _instances(cls, actors: dict[str, Actor]) -> dict[str, Actor]:
        # RegistryUnion accepts prebuilt Python objects. Give every name its own
        # private state even when two keys were constructed from one declaration.
        for name, actor in actors.items():
            if not name or not isinstance(actor, Actor):
                raise ValueError(
                    f"Expected a named FC2 actor, got {name!r}: {type(actor).__name__}"
                )
            instance = type(actor).model_validate(actor)
            instance._name = name
            actors[name] = instance
        return actors

    @model_validator(mode="after")
    def link(self) -> Self:
        if not isinstance(self.entry, Entry):
            raise ValueError("Expected a registered FC2 entry")
        check_bindings(self.actors, self.actors, "actors")
        check_bindings(self.entry, self.actors, "entry")
        self.entry.validate_actors(self.actors)
        if set(self.sharded) & self.meshes.keys():
            raise ValueError("Use one mesh declaration per actor")
        if unknown := (set(self.sharded) | self.meshes.keys()) - self.actors.keys():
            raise ValueError(f"Unknown sharded actors {sorted(unknown)}")
        for name, placement in self.placements.items():
            missing = placement.root.keys() - self.actors.keys()
            if missing:
                raise ValueError(
                    f"Placement {name!r} has unknown actors {sorted(missing)}"
                )
        if self.initial is not None and self.initial not in self.placements:
            raise ValueError(f"Unknown initial placement {self.initial!r}")
        return self

    @property
    def peers(self) -> Peers:
        return self._peers

    @property
    def world(self) -> World:
        return self._world

    @property
    def shard(self) -> Shard:
        return self._shard

    def targets(self, actor: Actor) -> Ranks:
        # A switch on the device thread can publish a new placement at any time.
        placement = self._placement
        target = self._layouts[placement].get(actor.name)
        if target is None or self.actors.get(actor.name) is not actor:
            raise RuntimeError(
                f"Actor {actor.name!r} is not ready on any rank in placement {placement!r}"
            )
        return target.ranks

    def destination(self, actor: Actor) -> int:
        ranks = self.targets(actor)
        if self.world.rank not in ranks:
            index = self._cursor.get(actor.name, self.world.rank)
            self._cursor[actor.name] = index + 1
            return ranks[index % len(ranks)]
        return self.world.rank

    @property
    def queue(self) -> DeviceQueue:
        if self._queue is None:
            raise RuntimeError("The runtime is not running")
        return self._queue

    @property
    def resources(self) -> AsyncExitStack:
        """Per-run cleanup for resources owned by this rank's asyncio loop."""
        return self._resources

    def require(self, actor: Actor) -> None:
        if actor.name not in self._ready or self.actors.get(actor.name) is not actor:
            raise RuntimeError(
                f"Actor {actor.name!r} is not ready on rank {self.world.rank} in placement {self._placement!r}"
            )

    def _layout(self, rules: dict[str, str | Target]) -> dict[str, Target]:
        world = self.world
        result = {}
        for name, rule in rules.items():
            topology = world.topology.get(name)
            if isinstance(rule, Target):
                world.validate(rule.ranks)
                target = rule
            else:
                ranks = (
                    topology.ranks
                    if topology
                    else tuple(i for i in world.ranks if i not in world.cpu_ranks)
                )
                target = Target(use=rule, ranks=ranks or world.ranks)
            if topology:
                active = set(target.ranks)
                if not active.issubset(topology.ranks) or any(
                    active.intersection(replica) and not active.issuperset(replica)
                    for replica in topology.replicas
                ):
                    raise ValueError(
                        f"Placement of {name!r} must select complete replicas in {topology.replicas}"
                    )
            result[name] = target
        return result

    def _apply(self, placement: str | None) -> None:
        target = {}
        for name, rule in self._layouts[placement].items():
            topology = self.world.topology.get(name)
            if (
                topology
                and name not in self._initialized
                and rule.ranks != topology.ranks
            ):
                raise ValueError(
                    f"First load of {name!r} requires the full mesh {topology.ranks} for collective initialization"
                )
            self._initialized.add(name)
            if self.world.rank in rule.ranks:
                target[name] = rule.use
        # Lifecycle changes happen on the device thread, after already-launched work.
        previous = self._ready
        self._ready = {
            name: use for name, use in previous.items() if target.get(name) == use
        }
        for name in previous:
            if name not in target:
                self.actors[name].sleep()
        # Park the optimizer on a retained policy before bringing new actors in.
        order = [name for name in target if name in previous]
        order.extend(name for name in target if name not in previous)
        for name in order:
            use = target[name]
            if self._ready.get(name) == use:
                continue
            actor = self.actors[name]
            if actor._device is None:
                actor._device = self.queue.device
                self._loaded.append(actor)
                actor.load()
            actor.wake(use)
        self._ready = target
        self._placement = placement

    async def barrier(self) -> None:
        """Entries can explicitly wait for passive workers as well as one another."""
        await _joined(self.world.agree(("barrier", None)))

    async def worker(self) -> None:
        while True:
            action, name = await self.world.agree(None)
            if action == "exit" or action == "phase failed":
                return
            if action == "switch":
                async with self.shard.sequence:
                    await self._switch(name)

    async def switch(self, name: str | None) -> None:
        if name is not None and name not in self.placements:
            raise ValueError(f"Unknown placement {name!r}")

        async def issue() -> None:
            async with self.shard.sequence:
                await self.world.agree(("switch", name))
                await self._switch(name)

        await _joined(issue())

    async def _switch(self, name: str | None) -> None:
        if self._queue is None:
            self._apply(name)
        else:
            await self.shard.spmd(
                self.world.ranks, lambda: self.queue.submit(self._apply, name)
            )

    @asynccontextmanager
    async def placement(self, name: str | None) -> AsyncGenerator[None]:
        if name is None:
            yield
            return
        previous = self._placement
        await self.switch(name)
        try:
            yield
        except BaseException as error:
            if self.world.size > 1:
                try:
                    await self.world.agree(("phase failed", None))
                except RuntimeError as peer_error:
                    error.add_note(str(peer_error))
            raise
        await self.switch(previous)

    async def invoke(self, name: str, method: str, /, *args: Any, **kwargs: Any) -> Any:
        """Invoke an exported method with the usual placement policy."""
        dest = self.destination(self.actors[name])
        return await self.invoke_on(dest, name, method, *args, **kwargs)

    async def invoke_on(
        self, rank: int, name: str, method: str, /, *args: Any, **kwargs: Any
    ) -> Any:
        actor = self.actors[name]
        fn = getattr(type(actor), method, None)
        if not hasattr(fn, "__fc2_rpc__"):
            raise ValueError(f"{name}.{method} is not an exported actor coroutine")
        if rank not in self.targets(actor):
            raise ValueError(f"{name} is not active on rank {rank}")
        return await dispatch(rank, actor, actor, fn, args, kwargs)

    async def broadcast(
        self, name: str, method: str, /, *args: Any, **kwargs: Any
    ) -> dict[int, Any]:
        """Issue one RPC per active rank. A failed call cannot roll back peer mutations."""
        ranks = self.targets(self.actors[name])
        async with asyncio.TaskGroup() as tasks:
            calls = {
                rank: tasks.create_task(
                    self.invoke_on(rank, name, method, *args, **kwargs)
                )
                for rank in ranks
            }
        return {rank: task.result() for rank, task in calls.items()}

    def _close(self) -> None:
        with ExitStack() as stack:
            for actor in self._loaded:
                stack.callback(setattr, actor, "_device", None)
                stack.callback(actor.close)

    async def _serve(self) -> Any:
        async with AsyncExitStack() as self._resources:
            try:
                # Initial loading has the same failure boundary as a later wake.
                # Peers cannot send requests until all ranks exchange endpoints.
                if self._queue is None:
                    self._apply(self.initial)
                else:
                    await self.queue.submit(self._apply, self.initial)
                return await self.peers.serve()
            finally:
                # Child tasks can still use rank-local resources in their finalizers.
                leftover = asyncio.all_tasks() - {asyncio.current_task()}
                for task in leftover:
                    task.cancel()
                await asyncio.gather(*leftover, return_exceptions=True)

    def run(self) -> Any:
        """Run once on this thread. Entry.main and its children share one asyncio loop."""
        if self._queue is not None:
            raise RuntimeError("Runtime.run cannot be nested")
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("Call Runtime.run outside an asyncio loop")
        kind = self.device
        if kind == "auto":
            kind = "cuda" if torch.cuda.is_available() else "cpu"

        meshes = dict(self.meshes)
        for name in self.sharded:
            meshes[name] = Mesh(shard=int(os.environ.get("WORLD_SIZE", "1")))
        self._world = World(kind, self.cpu_ranks, self.entry_ranks, meshes)
        self._peers = Peers()
        self._shard = Shard()
        self._layouts = {
            name: self._layout(p.root) for name, p in self.placements.items()
        }
        self._layouts[None] = self._layout(dict.fromkeys(self.actors, "default"))
        token = _current.set(self)
        try:
            self.world.open()
            self.shard.configure()
            if self.world.device.type == "cuda" or any(
                self.world.rank in target.ranks
                for layout in self._layouts.values()
                for target in layout.values()
            ):
                self._queue = DeviceQueue(self.world, self.batch_wait_seconds)
            try:
                if self._queue is None:
                    return asyncio.run(self._serve())
                return self.queue.run(self._serve())
            finally:
                self._close()
        finally:
            self.world.close()
            self._cursor.clear()
            self._loaded.clear()
            self._ready.clear()
            self._initialized.clear()
            self._queue = None
            _current.reset(token)


async def switch(name: str) -> None:
    await current().switch(name)
