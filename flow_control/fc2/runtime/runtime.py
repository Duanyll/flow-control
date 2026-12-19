"""A runtime owns one device queue, its resident actors and a single application loop."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncGenerator, Callable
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
from .control import Control
from .device import DeviceQueue
from .operations import dispatch
from .peers import Peers
from .world import Mesh, Ranks, World

type Decision = tuple[str, str]  # switch and a placement, or exit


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
    collective_timeout_seconds: float | None = Field(
        default=None, gt=0, allow_inf_nan=False
    )
    """End the job from a rank that has waited this long for the others to make
    a call that every rank makes. Unlimited by default."""
    placements: dict[str, Placement] = Field(default_factory=dict)
    initial: str = "default"
    """`default` wakes every actor as `default` unless `placements` defines it."""
    sharded: tuple[str, ...] = ()
    meshes: dict[str, Mesh] = Field(default_factory=dict)
    entry_ranks: Ranks | None = None
    cpu_ranks: Ranks = ()

    _resources: AsyncExitStack = PrivateAttr()
    _world: World = PrivateAttr()
    _peers: Peers = PrivateAttr()
    _control: Control = PrivateAttr()
    _exit: asyncio.Event = PrivateAttr()
    _leaving: asyncio.Task[None] = PrivateAttr()
    _placement: str = PrivateAttr(default="default")
    _cursor: dict[str, int] = PrivateAttr(default_factory=dict)
    _queue: DeviceQueue | None = PrivateAttr(default=None)
    _loaded: list[Actor] = PrivateAttr(default_factory=list)
    _ready: dict[str, str] = PrivateAttr(default_factory=dict)
    _layouts: dict[str, dict[str, Target]] = PrivateAttr(default_factory=dict)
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
        if self.initial not in {"default", *self.placements}:
            raise ValueError(f"Unknown initial placement {self.initial!r}")
        return self

    @property
    def peers(self) -> Peers:
        return self._peers

    @property
    def world(self) -> World:
        return self._world

    @property
    def control(self) -> Control:
        return self._control

    @property
    def exiting(self) -> bool:
        """Every entry has returned and no rank needs this one any more."""
        return self._exit.is_set()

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

    def require(
        self, actor: Actor, use: str | None = None, whole: bool = False
    ) -> None:
        """An unrestricted `default` actor serves every use a call can declare."""
        name, placement = actor.name, self._placement
        ready = self._ready.get(name)
        if ready is None or self.actors.get(name) is not actor:
            raise RuntimeError(
                f"Actor {name!r} is not ready on rank {self.world.rank} in placement {placement!r}"
            )
        if use is not None and ready not in (use, "default"):
            raise RuntimeError(
                f"Actor {name!r} is not ready for {use!r}: placement {placement!r} wakes it for {ready!r}"
            )
        mesh = self.world.topology.get(name)
        target = self._layouts[placement].get(name)
        if whole and mesh and (target is None or target.ranks != mesh.ranks):
            raise RuntimeError(
                f"Actor {name!r} is not ready on its full mesh {mesh.ranks} in placement {placement!r}"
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

    def _apply(self, placement: str) -> None:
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
        # The loop sees the previous placement until this one is complete.
        previous = self._ready
        for name in previous:
            if name not in target:
                self.actors[name].sleep()
        # Park the optimizer on a retained policy before bringing new actors in.
        order = [name for name in target if name in previous]
        order.extend(name for name in target if name not in previous)
        for name in order:
            use = target[name]
            if previous.get(name) == use:
                continue
            actor = self.actors[name]
            if actor._device is None:
                actor._device = self.queue.device
                self._loaded.append(actor)
                actor.load()
            actor.wake(use)
        self._ready = target
        self._placement = placement

    def _ordered[**P](
        self, fn: Callable[P, None], *args: P.args, **kwargs: P.kwargs
    ) -> asyncio.Future[None]:
        """Run after the shared device operations this rank has heard of so far."""
        if self._queue is not None:
            return self.queue.submit(fn, *args, **kwargs)
        fn(*args, **kwargs)
        done = asyncio.get_running_loop().create_future()
        done.set_result(None)
        return done

    async def _confirm(
        self,
        done: asyncio.Future[None],
        decision: Decision,
        then: Callable[[list[Any]], None] | None = None,
    ) -> None:
        await done
        # Loading a model can take longer than any wait for a peer's call.
        await self.control.gather(
            "applied", self.world.ranks, decision, then=then, bounded=False
        )

    async def _leave(self, decision: Decision) -> None:
        # A rank stops only after its own proposals are answered and its device
        # has run every shared operation, so no peer is left inside one.
        await self.peers.drain()
        flushed = self._ordered(lambda: None)
        await self._confirm(flushed, decision, then=lambda _: self._exit.set())

    def _decided(self, decision: Decision) -> asyncio.Task[None]:
        """Every rank hears a decision at the same place in the hub's order."""
        action, name = decision
        if action == "switch":
            # Other ranks wait for this confirmation even if the caller left.
            applied = self._ordered(self._apply, name)
            return self.peers.start(self._confirm(applied, decision))
        self._leaving = asyncio.create_task(self._leave(decision))
        return self._leaving

    async def _decide(self, decision: Decision) -> None:
        """Returns once every rank has acted on what the entries decided."""
        world = self.world
        heard: list[asyncio.Task[None]] = []
        await self.control.gather(
            "world",
            world.entries.ranks,
            decision,
            then=lambda _: heard.append(self._decided(decision)),
            audience=world.ranks,
        )
        await asyncio.shield(heard[0])

    async def switch(self, name: str) -> None:
        """Every entry calls this. It returns once all ranks have applied the change."""
        if name not in self._layouts:
            raise ValueError(f"Unknown placement {name!r}")
        await self._decide(("switch", name))

    @asynccontextmanager
    async def placement(self, name: str | None) -> AsyncGenerator[None]:
        """Switch for the body and back. None keeps the current placement."""
        if name is None:
            yield
            return
        previous = self._placement
        await self.switch(name)
        yield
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
                self._exit = asyncio.Event()
                self.control.open()
                self.control.listen("world", self._decided)
                await self.peers.open()
                # Initial loading has the same failure boundary as a later wake.
                # No entry starts before every rank has loaded.
                loaded = self._ordered(self._apply, self.initial)
                await self._confirm(loaded, ("switch", self.initial))
                if self.world.entries.rank < 0:
                    await self._exit.wait()
                    return None
                result = await self.entry.main()
                await self._decide(("exit", ""))
                return result
            except BaseException as error:
                # Other ranks cannot go on without this one, and cleanup could
                # wait on them forever.
                self.world.abort_distributed(error)
                raise
            finally:
                self.peers.close()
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
        self._control = Control()
        rules: dict[str, dict[str, str | Target]] = {
            "default": dict.fromkeys(self.actors, "default")
        }
        rules.update((name, p.root) for name, p in self.placements.items())
        self._layouts = {name: self._layout(rule) for name, rule in rules.items()}
        token = _current.set(self)
        try:
            self.world.open()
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
