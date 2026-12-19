"""Typed device methods and value-only coroutine entry points."""

import asyncio
from collections.abc import Callable, Coroutine, Hashable
from functools import partial, wraps
from typing import Any, Concatenate, Protocol, overload

import torch

from .actors import Actor, Config, check_bindings, current, programs
from .device import OpRejected, upload
from .row import map_tensors


async def _joined[T](coro: Coroutine[Any, Any, T]) -> T:
    """A cancellation cannot retract an announced collective or remote call."""
    request = asyncio.create_task(coro)
    try:
        return await asyncio.shield(request)
    except asyncio.CancelledError:
        while not request.done():
            try:
                await asyncio.shield(request)
            except asyncio.CancelledError:
                continue
        raise


def _checked[A: Actor, **P, T](
    fn: Callable[Concatenate[A, P], T],
) -> Callable[Concatenate[A, P], T]:
    # A queued op (in particular a partial batch) may outlive a placement.
    def run(actor: A, /, *args: P.args, **kwargs: P.kwargs) -> T:
        try:
            current().require(actor)
        except RuntimeError as error:
            raise OpRejected(str(error)) from error
        return fn(actor, *args, **kwargs)

    return run


class _Op:
    def __call__[A: Actor, **P, T](
        self, fn: Callable[Concatenate[A, P], T]
    ) -> Callable[Concatenate[A, P], Coroutine[Any, Any, T]]:
        run = _checked(fn)

        @wraps(fn)
        async def call(actor: A, /, *args: P.args, **kwargs: P.kwargs) -> T:
            rt = current()
            rt.require(actor)
            return await rt.queue.submit(run, actor, *args, **kwargs)

        return call

    def spmd[A: Actor, **P, T](
        self, fn: Callable[Concatenate[A, P], T]
    ) -> Callable[Concatenate[A, P], Coroutine[Any, Any, T]]:
        """All ranks of the actor's mesh call in the same order with local inputs."""

        run = _checked(fn)

        @wraps(fn)
        async def call(actor: A, /, *args: P.args, **kwargs: P.kwargs) -> T:
            rt = current()
            rt.require(actor)
            mesh = rt.world.topology.get(actor.name)
            if mesh is None or len(mesh.ranks) == 1:
                return await rt.queue.submit(run, actor, *args, **kwargs)

            async def issue() -> T:
                async with rt.shard.sequence:
                    # A preceding switch may have changed the active replicas.
                    if rt.targets(actor) != mesh.ranks:
                        raise RuntimeError(
                            f"SPMD op {actor.name}.{call.__name__} requires the full mesh {mesh.ranks}"
                        )
                    await asyncio.to_thread(
                        mesh.rendezvous, actor.name, call.__qualname__
                    )
                    return await rt.shard.spmd(
                        mesh.ranks,
                        lambda: rt.queue.submit(run, actor, *args, **kwargs),
                    )

            return await _joined(issue())

        return call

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
            @_checked
            def run(actor: A, mode: M, items: list[I]) -> list[O]:
                results = fn(actor, mode, items)
                if len(results) != len(items):
                    raise RuntimeError(
                        f"{actor.name}.{call.__name__} returned {len(results)} outputs for {len(items)} inputs"
                    )
                return results

            @wraps(fn)
            async def call(actor: A, mode: M, item: I) -> O:
                rt = current()
                rt.require(actor)
                if sharded and actor.shard_group is not None:
                    return await rt.shard.submit(actor, call.__name__, mode, item)
                key = (actor.name, fn, mode)
                post = rt.queue.batches.get(key)
                if post is None:
                    size = getattr(actor, limit) if isinstance(limit, str) else limit
                    post = rt.queue.batched(partial(run, actor, mode), size)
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
        return await execute(actor, obj, exported.__fc2_rpc__, args, kwargs)
    payload = None
    if obj is not actor:
        cls = type(obj)
        payload = (
            f"{cls.__module__}.{cls.__qualname__}",
            obj.model_dump(mode="json"),
        )
    values = map_tensors((args, kwargs), _inference_value)
    result = await _joined(
        rt.peers.request(dest, "rpc", actor.name, exported.__name__, payload, values)
    )
    return map_tensors(result, lambda t: upload(t, rt.world.device))


async def execute(
    actor: Actor, obj: Config, method: Callable[..., Any], args: tuple, kwargs: dict
) -> Any:
    current().require(actor)
    args, kwargs = map_tensors(
        (args, kwargs), lambda t: upload(_inference_value(t), actor.device)
    )
    return map_tensors(await method(obj, *args, **kwargs), _inference_value)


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
