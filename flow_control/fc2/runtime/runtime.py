"""A runtime owns one device queue, its resident actors and a single application loop."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Generator
from contextlib import ExitStack, asynccontextmanager, contextmanager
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
from .peers import Peers
from .shard import Shard
from .world import World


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

    _world: World = PrivateAttr()
    _peers: Peers = PrivateAttr()
    _shard: Shard = PrivateAttr()
    _placement: str | None = PrivateAttr(default=None)
    _targets: dict[str, str | Target] = PrivateAttr(default_factory=dict)
    _cursor: dict[str, int] = PrivateAttr(default_factory=dict)
    _queue: DeviceQueue | None = PrivateAttr(default=None)
    _loaded: list[Actor] = PrivateAttr(default_factory=list)
    _ready: dict[str, str] = PrivateAttr(default_factory=dict)
    _busy: int = PrivateAttr(default=0)
    _switching: bool = PrivateAttr(default=False)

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
        if unknown := set(self.sharded) - self.actors.keys():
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

    def destination(self, actor: Actor) -> int:
        target = self._targets.get(actor.name)
        if isinstance(target, Target) and self.world.rank not in target.ranks:
            index = self._cursor.get(actor.name, self.world.rank)
            self._cursor[actor.name] = index + 1
            return target.ranks[index % len(target.ranks)]
        return self.world.rank

    @property
    def queue(self) -> DeviceQueue:
        if self._queue is None:
            raise RuntimeError("The runtime is not running")
        return self._queue

    @contextmanager
    def call(self, actor: Actor) -> Generator[None]:
        if (
            self._switching
            or actor.name not in self._ready
            or self.actors.get(actor.name) is not actor
        ):
            raise RuntimeError(f"Actor {actor.name!r} is not ready on this runtime")
        self._busy += 1
        try:
            yield
        finally:
            self._busy -= 1

    def _apply(self, placement: str | None) -> None:
        self._placement = placement
        self._targets = (
            self.placements[placement].root
            if placement is not None
            else dict.fromkeys(self.actors, "default")
        )
        target = {}
        for name, rule in self._targets.items():
            if isinstance(rule, str):
                target[name] = rule
            elif self.world.rank in rule.ranks:
                target[name] = rule.use
        # Lifecycle changes happen on the device thread, after already-launched work.
        for name in self._ready:
            if name not in target:
                self.actors[name].sleep()
        # Park the optimizer on a retained policy before bringing new actors in.
        order = [name for name in target if name in self._ready]
        order.extend(name for name in target if name not in self._ready)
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
        self._ready = target.copy()

    async def boundary(self, label: str) -> None:
        # While waiting for other entries we may still be serving their requests.
        await self.peers.drain()
        await self.world.agree(label)
        if self._busy or self._switching:
            raise RuntimeError("Join active actor calls before switching placements")

    async def switch(self, name: str | None) -> None:
        if name is not None and name not in self.placements:
            raise ValueError(f"Unknown placement {name!r}")
        await self.boundary(f"switch {name!r}")
        self._switching = True
        await self.queue.submit(self._apply, name)
        self._switching = False
        await self.world.barrier()

    @asynccontextmanager
    async def placement(self, name: str | None) -> AsyncGenerator[None]:
        previous = self._placement
        if name is not None:
            await self.switch(name)
        else:
            await self.boundary("phase begin")
        try:
            yield
        except BaseException as error:
            if self.world.size > 1:
                try:
                    await self.world.agree("phase failed")
                except RuntimeError as peer_error:
                    error.add_note(str(peer_error))
            raise
        if name is None:
            await self.boundary("phase done")
        else:
            await self.switch(previous)

    async def invoke(self, name: str, method: str, /, *args: Any, **kwargs: Any) -> Any:
        """Local receiver for a call addressed by actor and exported method."""
        actor = self.actors[name]
        fn = getattr(type(actor), method, None)
        if fn is None or not getattr(fn, "__fc2_rpc__", False):
            raise ValueError(f"{name}.{method} is not an exported actor coroutine")
        return await fn(actor, *args, **kwargs)

    def _close(self) -> None:
        with ExitStack() as stack:
            for actor in self._loaded:
                stack.callback(setattr, actor, "_device", None)
                stack.callback(actor.close)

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
        self._world = World(kind)
        self._peers = Peers()
        self._shard = Shard()
        for placement in self.placements.values():
            for name, target in placement.root.items():
                if isinstance(target, Target):
                    ranks = set(target.ranks)
                    if not ranks.issubset(range(self.world.size)) or len(ranks) != len(
                        target.ranks
                    ):
                        raise ValueError(f"Invalid ranks for {name}: {target.ranks}")
                    if name in self.sharded and len(ranks) != self.world.size:
                        raise ValueError(f"Sharded actor {name} needs all ranks")
        token = _current.set(self)
        try:
            self.world.open()
            self._queue = DeviceQueue(self.world.device, self.batch_wait_seconds)
            try:
                self._apply(self.initial)
                return self.queue.run(self.peers.serve())
            finally:
                self._close()
        finally:
            self.world.close()
            self._cursor.clear()
            self._loaded.clear()
            self._ready.clear()
            self._switching = False
            self._queue = None
            _current.reset(token)


async def switch(name: str) -> None:
    await current().switch(name)
