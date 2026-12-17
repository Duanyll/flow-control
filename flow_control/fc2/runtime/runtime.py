"""The local runtime owns a device queue, named actors and a single application loop."""

from __future__ import annotations

import asyncio
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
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


class Placement(RootModel[dict[str, str]]):
    """Local target uses keyed by actor name. Omitted actors can sleep."""


class Runtime(Config):
    imports: tuple[str, ...] = ()
    actors: dict[str, ActorSpec] = Field(default_factory=dict)
    entry: EntrySpec
    device: Literal["cpu", "cuda", "auto"] = "auto"
    batch_wait_seconds: float = Field(default=0.001, ge=0, allow_inf_nan=False)
    placements: dict[str, Placement] = Field(default_factory=dict)
    initial: str | None = None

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

    def _apply(self, target: dict[str, str]) -> None:
        # Lifecycle changes happen on the device thread, after already-launched work.
        for name in self._ready:
            if name not in target:
                self.actors[name].sleep()
        for name, use in target.items():
            if self._ready.get(name) == use:
                continue
            actor = self.actors[name]
            if actor._device is None:
                actor._device = self.queue.device
                self._loaded.append(actor)
                actor.load()
            actor.wake(use)
        self._ready = target.copy()

    async def switch(self, name: str) -> None:
        """Called at an application-owned boundary, never inferred from queue idleness."""
        if name not in self.placements:
            raise ValueError(f"Unknown placement {name!r}")
        if self._busy or self._switching:
            raise RuntimeError("Join active actor calls before switching placements")
        self._switching = True
        # A failed or cancelled switch can leave resources partially moved.
        # Keep calls blocked until run() closes all loaded actors.
        await self.queue.submit(self._apply, self.placements[name].root)
        self._switching = False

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
        device = (
            torch.device(kind, torch.cuda.current_device())
            if kind == "cuda"
            else torch.device("cpu")
        )
        token = _current.set(self)
        try:
            self._queue = DeviceQueue(device, self.batch_wait_seconds)
            target = (
                self.placements[self.initial].root
                if self.initial is not None
                else dict.fromkeys(self.actors, "default")
            )
            try:
                self._apply(target)
                return self.queue.run(self.entry.main())
            finally:
                self._close()
        finally:
            self._loaded.clear()
            self._ready.clear()
            self._switching = False
            self._queue = None
            _current.reset(token)


async def switch(name: str) -> None:
    await current().switch(name)
