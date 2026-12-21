"""Typed device methods and value-only coroutine entry points."""

import inspect
from collections.abc import Callable, Coroutine, Hashable
from functools import cache, partial, wraps
from types import FunctionType
from typing import Any, Concatenate, Protocol, overload

import torch

from .actors import (
    Actor,
    Config,
    check_bindings,
    current,
    programs,
    require_entry,
    serving,
)
from .device import OpRejected, upload
from .row import map_tensors
from .telemetry import Label, active, detail


def _checked(fn: Callable[..., Any], *, whole: bool = False) -> Callable[..., Any]:
    name = getattr(fn, "__name__", type(fn).__name__)

    # A queued op (in particular a partial batch) may outlive a placement.
    def run(actor: Actor, /, *args: Any, **kwargs: Any) -> Any:
        try:
            current().require(actor, whole=whole)
        except RuntimeError as error:
            if whole:
                # An ordered SPMD call cannot be rejected on just this rank.
                raise
            raise OpRejected(str(error)) from error
        if recorder := active.get():
            window = recorder.device
            with window.call(Label("op", actor.name, name), window.timing):
                return fn(actor, *args, **kwargs)
        return fn(actor, *args, **kwargs)

    return run


def _local(fn: Callable[..., Any]) -> Callable[..., Any]:
    run = _checked(fn)

    @wraps(fn)
    async def call(actor: Actor, /, *args: Any, **kwargs: Any) -> Any:
        rt = current()
        rt.require(actor)
        return await rt.queue.submit(run, actor, *args, **kwargs)

    return call


@cache
def _spmd_tag(cls: type[Actor], method: FunctionType) -> str:
    # A factory can bind several closures with the same qualname to one actor.
    for base in cls.__mro__:
        for name, member in vars(base).items():
            if member is method:
                return f"{base.__module__}.{base.__qualname__}.{name}"
    # Free functions such as the checkpoint operations live at module scope.
    return f"{method.__module__}.{method.__qualname__}"


def _spmd(fn: Callable[..., Any]) -> Callable[..., Any]:
    local = _local(fn)

    run = _checked(fn, whole=True)

    @wraps(fn)
    async def call(actor: Actor, /, *args: Any, **kwargs: Any) -> Any:
        rt = current()
        mesh = rt.world.topology.get(actor.name)
        if mesh is None:
            return await local(actor, *args, **kwargs)
        if passive := set(mesh.ranks) - set(rt.world.entries.ranks):
            raise RuntimeError(
                f"{call.__qualname__} is called by the entry on every rank of mesh "
                f"{mesh.ranks}, but ranks {sorted(passive)} run no entry"
            )

        require_entry(call.__qualname__)
        try:
            rt.require(actor, whole=True)
        except RuntimeError as error:
            # Skipping even one rank's contribution can pair two different steps.
            rt.world.abort_distributed(error)
            raise
        return await rt.control.ordered(
            ("mesh", actor.name),
            mesh.ranks,
            _spmd_tag(type(actor), call),
            lambda: rt.queue.submit(run, actor, *args, **kwargs),
        )

    return call


world_ops: dict[str, Callable[..., None]] = {}


class _Op:
    def world[**P](
        self, fn: Callable[P, None], /
    ) -> Callable[P, Coroutine[Any, Any, None]]:
        """Every entry agrees on one call. Every rank runs it on its device thread."""
        if (
            not inspect.isfunction(fn)
            or "." in fn.__qualname__
            or inspect.iscoroutinefunction(fn)
            or inspect.isgeneratorfunction(fn)
            or inspect.isasyncgenfunction(fn)
        ):
            raise TypeError("@op.world requires a synchronous module-level function")
        name = f"{fn.__module__}.{fn.__qualname__}"
        if name in world_ops:
            raise ValueError(f"Duplicate world operation {name}")
        world_ops[name] = fn

        @wraps(fn)
        async def call(*args: P.args, **kwargs: P.kwargs) -> None:
            await current()._call_world(name, args, kwargs)

        return call

    def __call__[A: Actor, **P, T](
        self, fn: Callable[Concatenate[A, P], T], /
    ) -> Callable[Concatenate[A, P], Coroutine[Any, Any, T]]:
        return _local(fn)

    def spmd[A: Actor, **P, T](
        self, fn: Callable[Concatenate[A, P], T], /
    ) -> Callable[Concatenate[A, P], Coroutine[Any, Any, T]]:
        return _spmd(fn)

    def batch[A: Actor, M: Hashable, I, O](
        self, *, limit: str | int, sharded: bool = False
    ) -> Callable[
        [Callable[[A, M, list[I]], list[O]]],
        Callable[[A, M, I], Coroutine[Any, Any, O]],
    ]:
        """One FIFO per actor, method and mode. The actor handles shape compatibility."""

        def decorate(
            fn: Callable[[A, M, list[I]], list[O]],
        ) -> Callable[[A, M, I], Coroutine[Any, Any, O]]:
            @wraps(fn)
            def checked(actor: A, mode: M, items: list[I]) -> list[O]:
                if recorder := active.get():
                    recorder.device.stats[
                        Label("op", actor.name, call.__name__)
                    ].histograms["rows"].add(len(items))
                results = fn(actor, mode, items)
                if len(results) != len(items):
                    raise RuntimeError(
                        f"{actor.name}.{call.__name__} returned {len(results)} outputs for {len(items)} inputs"
                    )
                return results

            run = _checked(checked)

            @wraps(fn)
            async def call(actor: A, mode: M, item: I) -> O:
                rt = current()
                rt.require(actor)
                if sharded and actor.shard_group is not None:
                    return await rt.control.submit(actor, call.__name__, mode, item)
                key = (actor.name, fn, mode)
                post = rt.queue.batches.get(key)
                if post is None:
                    size = getattr(actor, limit) if isinstance(limit, str) else limit
                    post = rt.queue.batched(
                        partial(run, actor, mode), size, actor.name, call.__name__
                    )
                    rt.queue.batches[key] = post
                return await post(item)

            if sharded:
                call.__dict__["__fc2_sharded__"] = run, limit
            return call

        return decorate


op = _Op()


def _inference_value(value: torch.Tensor) -> torch.Tensor:
    if value.requires_grad:
        raise ValueError(
            "RPC cannot carry an autograd graph. Detach inference values explicitly."
        )
    return value


class _RpcDecorator(Protocol):
    def __call__[**P, T](
        self, fn: Callable[P, Coroutine[Any, Any, T]], /
    ) -> Callable[P, Coroutine[Any, Any, T]]: ...


@overload
def rpc[**P, T](
    fn: Callable[P, Coroutine[Any, Any, T]], /
) -> Callable[P, Coroutine[Any, Any, T]]: ...


@overload
def rpc(*, inputs: str | None = None, on: str | None = None) -> _RpcDecorator: ...


def rpc(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    inputs: str | None = None,
    on: str | None = None,
) -> Any:
    """Export one method. A program's on field identifies its bound actor."""

    def decorate(method: Callable[..., Any]) -> Any:
        @wraps(method)
        async def call(obj: Config, *args: Any, **kwargs: Any) -> Any:
            rt = current()
            actor = getattr(obj, on).get() if on else obj
            if not isinstance(actor, Actor):
                raise TypeError("A program RPC requires on=<actor field>")
            return await dispatch(rt.destination(actor), actor, obj, call, args, kwargs)

        call.__dict__["__fc2_inputs__"] = inputs
        call.__dict__["__fc2_rpc__"] = method
        call.__dict__["__fc2_on__"] = on
        return call

    return decorate if fn is None else decorate(fn)


async def dispatch(
    dest: int,
    actor: Actor,
    obj: Config,
    exported: Any,
    args: tuple,
    kwargs: dict,
) -> Any:
    rt = current()
    if (inputs := exported.__fc2_inputs__) is not None:
        args = getattr(obj, inputs)(*args, **kwargs)
        kwargs = {}
    if dest == rt.world.rank:
        with detail("local_rpc", actor.name, exported.__name__):
            return await execute(actor, obj, exported.__fc2_rpc__, args, kwargs)
    payload = None
    if obj is not actor:
        cls = type(obj)
        payload = (
            f"{cls.__module__}.{cls.__qualname__}",
            obj.model_dump(mode="json"),
        )
    values = map_tensors((args, kwargs), _inference_value)
    result = await rt.peers.request(
        dest, "rpc", actor.name, exported.__name__, payload, values
    )
    return map_tensors(result, lambda t: upload(t, rt.world.device))


async def execute(
    actor: Actor, obj: Config, method: Callable[..., Any], args: tuple, kwargs: dict
) -> Any:
    current().require(actor)
    args, kwargs = map_tensors(
        (args, kwargs), lambda t: upload(_inference_value(t), actor.device)
    )
    token = serving.set(True)
    try:
        return map_tensors(await method(obj, *args, **kwargs), _inference_value)
    finally:
        serving.reset(token)


async def receive(
    name: str, method: str, program: tuple[str, dict] | None, values: tuple
) -> Any:
    """Execute the original body at destination without routing or projecting twice."""
    rt = current()
    actor = rt.actors[name]
    obj: Config = actor
    if program:
        cls, fields = program
        obj = programs[cls].model_validate(fields)
        check_bindings(obj, rt.actors, cls)
    fn = getattr(type(obj), method, None)
    body = getattr(fn, "__fc2_rpc__", None)
    on = getattr(fn, "__fc2_on__", None)
    if body is None or (getattr(obj, on).get() if on else obj) is not actor:
        raise ValueError(f"Invalid RPC target {name}.{method}")
    return await execute(actor, obj, body, *values)
