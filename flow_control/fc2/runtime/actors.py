"""Named actors and typed, serializable dependencies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, get_args

import torch
import torch.distributed as dist
from pydantic import (
    BaseModel,
    ConfigDict,
    GetCoreSchemaHandler,
    GetPydanticSchema,
    PrivateAttr,
    SerializeAsAny,
)
from pydantic_core import core_schema
from torch.distributed.device_mesh import DeviceMesh

from flow_control.utils.registry import Registry, RegistryUnion

if TYPE_CHECKING:
    from .runtime import Runtime

_current: ContextVar[Runtime] = ContextVar("fc2_runtime")
# A local RPC has the same permissions as one received over TCP.
serving: ContextVar[bool] = ContextVar("fc2_serving", default=False)


def require_entry(call: str) -> None:
    if serving.get():
        raise RuntimeError(
            f"{call} belongs to the entry program. RPC handlers cannot make collective calls."
        )


def current() -> Runtime:
    runtime = _current.get(None)
    if runtime is None:
        raise RuntimeError("No active FC2 runtime")
    return runtime


programs: dict[str, type[Config]] = {}


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, defer_build=True)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        # A subclass can inherit the exported method of a program.
        if any(getattr(fn, "__fc2_on__", None) for fn in vars(cls).values()) or any(
            base in programs.values() for base in cls.__bases__
        ):
            programs[f"{cls.__module__}.{cls.__qualname__}"] = cls


class Actor(Config, revalidate_instances="always"):
    """Public configuration rebuilds a fresh instance for each logical name.

    Lifecycle hooks run on the device thread. A first load is followed by wake.
    close must also release resources acquired by a partially failed load.
    """

    _name: str = PrivateAttr(default="")
    _device: torch.device | None = PrivateAttr(default=None)

    @property
    def name(self) -> str:
        return self._name

    @property
    def use(self) -> str:
        """The use applied by the current placement on this rank."""
        return current().require(self)

    @property
    def device(self) -> torch.device:
        if self._device is None:
            raise RuntimeError(f"Actor {self.name!r} has no local device")
        return self._device

    @property
    def mesh(self) -> DeviceMesh | None:
        topology = current().world.topology.get(self.name)
        return topology.mesh if topology else None

    @property
    def mesh_group(self) -> dist.ProcessGroup | None:
        """A CPU group over the whole mesh for seed files."""
        topology = current().world.topology.get(self.name)
        return topology.io if topology else None

    @property
    def shard_group(self) -> dist.ProcessGroup | None:
        mesh = self.mesh
        return (
            mesh.get_group("shard") if mesh is not None and mesh.size(-1) > 1 else None
        )

    def shard_gather(self, value: Any) -> list[Any]:
        """Inside a sharded device method, one small host value from every shard member."""
        rt = current()
        topology = rt.world.topology.get(self.name)
        replica = topology.replica(rt.world.rank) if topology else ()
        if len(replica) < 2:
            return [value]
        return rt.control.gather_sync(("shard", self.name), replica, "align", value)

    def load(self) -> None: ...
    def sleep(self) -> None: ...
    def wake(self, use: str) -> None: ...
    def close(self) -> None: ...


class Entry(Config, ABC):
    """An application program. Its mutable state belongs to one main call."""

    def validate_actors(self, actors: Mapping[str, Actor]) -> None: ...

    @abstractmethod
    async def main(self) -> Any: ...


actor_registry = Registry("fc2.actor", base=Actor)
entry_registry = Registry("fc2.entry", base=Entry)
ActorSpec = SerializeAsAny[Annotated[Actor, RegistryUnion(actor_registry, "type")]]
EntrySpec = SerializeAsAny[Annotated[Entry, RegistryUnion(entry_registry, "type")]]


@dataclass(frozen=True, slots=True)
class Binding[A: Actor]:
    name: str
    kind: type[A]

    @classmethod
    def schema(
        cls, source: object, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        (kind,) = get_args(source)
        return core_schema.no_info_after_validator_function(
            lambda name: cls(name, kind),
            core_schema.no_info_before_validator_function(
                lambda key: key.name if isinstance(key, Binding) else key,
                core_schema.str_schema(min_length=1),
            ),
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda key: key.name, return_schema=core_schema.str_schema()
            ),
        )

    def resolve(self, actors: Mapping[str, Actor]) -> A:
        actor = actors.get(self.name)
        if not isinstance(actor, self.kind):
            actual = type(actor).__name__ if actor is not None else "missing"
            raise ValueError(
                f"Actor {self.name!r} needs {self.kind.__name__}, got {actual}"
            )
        return actor

    def get(self) -> A:
        return self.resolve(current().actors)


type ActorName[A: Actor] = Annotated[Binding[A], GetPydanticSchema(Binding.schema)]


def check_bindings(value: Any, actors: Mapping[str, Actor], path: str) -> None:
    """Walk only public configuration, before loading any resources."""
    if isinstance(value, Binding):
        try:
            value.resolve(actors)
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from e
    elif isinstance(value, BaseModel):
        for name in type(value).model_fields:
            check_bindings(getattr(value, name), actors, f"{path}.{name}")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            check_bindings(item, actors, f"{path}.{key}")
    elif isinstance(value, list | tuple):
        for i, item in enumerate(value):
            check_bindings(item, actors, f"{path}[{i}]")
