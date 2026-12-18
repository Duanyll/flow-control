"""Typed device methods and value-only coroutine entry points."""

import asyncio
from collections.abc import Callable, Coroutine, Hashable
from functools import partial, wraps
from typing import Any, Concatenate, Protocol, overload

import torch

from .actors import Actor, Config, check_bindings, current, programs
from .device import upload
from .row import map_tensors


class _Op:
    def __call__[A: Actor, **P, T](
        self, fn: Callable[Concatenate[A, P], T]
    ) -> Callable[Concatenate[A, P], Coroutine[Any, Any, T]]:
        @wraps(fn)
        async def call(actor: A, /, *args: P.args, **kwargs: P.kwargs) -> T:
            rt = current()
            with rt.call(actor):
                return await rt.queue.submit(fn, actor, *args, **kwargs)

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
            @wraps(fn)
            async def call(actor: A, mode: M, item: I) -> O:
                rt = current()
                with rt.call(actor):
                    if sharded and actor.shard_group is not None:
                        return await rt.shard.submit(actor, call.__name__, mode, item)
                    key = (actor.name, fn, mode)
                    post = rt.queue.batches.get(key)
                    if post is None:
                        size = (
                            getattr(actor, limit) if isinstance(limit, str) else limit
                        )
                        post = rt.queue.batched(partial(fn, actor, mode), size)
                        rt.queue.batches[key] = post
                    return await post(item)

            if sharded:
                call.__dict__["__fc2_sharded__"] = fn, limit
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
    # A cancelled caller cannot retract work already launched on a peer.
    # Join its reply before an entry can switch the receiving placement.
    request = asyncio.create_task(
        rt.peers.request(dest, "rpc", actor.name, exported.__name__, payload, values)
    )
    try:
        result = await asyncio.shield(request)
    except asyncio.CancelledError:
        await request
        raise
    return map_tensors(result, lambda t: upload(t, rt.world.device))


async def execute(
    actor: Actor, obj: Config, method: Callable[..., Any], args: tuple, kwargs: dict
) -> Any:
    with current().call(actor):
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
