"""Typed device methods and value-only coroutine entry points."""

from collections.abc import Callable, Coroutine, Hashable
from functools import partial, wraps
from typing import Any, Concatenate, Protocol, overload

import torch

from .actors import Actor, current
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
        self, *, limit: str | int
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
                    key = (actor.name, fn, mode)
                    post = rt.queue.batches.get(key)
                    if post is None:
                        size = (
                            getattr(actor, limit) if isinstance(limit, str) else limit
                        )
                        post = rt.queue.batched(partial(fn, actor, mode), size)
                        rt.queue.batches[key] = post
                    return await post(item)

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
def rpc(*, inputs: str) -> _RpcDecorator: ...


def rpc(fn: Callable[..., Any] | None = None, /, *, inputs: str | None = None) -> Any:
    """Export an actor coroutine. Apply its request projection even on the local path."""

    def decorate(method: Callable[..., Any]) -> Any:
        @wraps(method)
        async def call(actor: Actor, *args: Any, **kwargs: Any) -> Any:
            with current().call(actor):
                if inputs is not None:
                    args = getattr(actor, inputs)(*args, **kwargs)
                    kwargs = {}
                args, kwargs = map_tensors(
                    (args, kwargs), lambda t: upload(_inference_value(t), actor.device)
                )
                result = await method(actor, *args, **kwargs)
                return map_tensors(result, _inference_value)

        call.__dict__["__fc2_rpc__"] = True
        return call

    return decorate if fn is None else decorate(fn)
