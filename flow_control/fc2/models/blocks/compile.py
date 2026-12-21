"""Compile each repeated block with only its declared sequence dimensions symbolic."""

import functools
import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import nn

from flow_control.fc2.runtime import Config

type DynamicDims = Mapping[str, Mapping[str, int]]
"""Block class to {forward argument: sequence dimension}."""


class TorchCompileConfig(Config):
    """`torch.compile` of every block's forward. Only the family's `dynamic_dims`
    are symbolic. Every other dimension specializes.

    On a mesh, leave `collective_timeout_seconds` unset or allow enough time
    for one rank to compile while its peers wait at the next collective."""

    backend: str = "inductor"
    mode: str | None = None
    """`"max-autotune-no-cudagraphs"` selects Inductor's GEMM templates. Each new
    graph then takes minutes, cached on disk."""
    fullgraph: bool = True
    """A graph break inside a block is a bug: a `ContextVar.set`, an `.item()`.
    False needs `gradient_checkpointing: "none"` on a training actor. A block
    that falls back to eager would recompute under the variant of the backward."""
    options: dict[str, str | int | bool] | None = None
    recompile_limit: int = 64
    """Graphs per compiled frame: weight sets x grad on / off x physical batch
    sizes x guard splits. Checkpointed blocks of every class share the wrapper's
    frame. Past it, `fullgraph` raises and a block without it runs eager."""

    def compile(self, function: Callable[..., Any]) -> Callable[..., Any]:
        # Process-wide. The config module declares `recompile_limit = 8` without
        # an annotation, so ty infers `Literal[8]`.
        torch._dynamo.config.recompile_limit = self.recompile_limit  # ty: ignore[invalid-assignment]
        options = self.model_dump(exclude_none=True, exclude={"recompile_limit"})
        return torch.compile(function, dynamic=False, **options)


def check_dynamic_dims(blocks: Sequence[nn.Module], dynamic_dims: DynamicDims) -> None:
    """A key no block class has, or an argument its forward lacks, is a typo
    that would otherwise specialize every sequence length."""
    signatures = {
        type(block).__name__: inspect.signature(block.forward) for block in blocks
    }
    if unknown := set(dynamic_dims) - set(signatures):
        raise ValueError(
            f"dynamic_dims names no block class: {sorted(unknown)}. "
            f"The model's blocks are {sorted(signatures)}."
        )
    for name, dims in dynamic_dims.items():
        if unknown := set(dims) - set(signatures[name].parameters):
            raise ValueError(
                f"dynamic_dims[{name!r}] names no forward argument: {sorted(unknown)}. "
                f"{name}.forward takes {list(signatures[name].parameters)}."
            )


def _marked(
    forward: Callable[..., Any], compiled: Callable[..., Any], dims: Mapping[str, int]
) -> Callable[..., Any]:
    signature = inspect.signature(forward)

    @functools.wraps(forward)
    def marked(*args: Any, **kwargs: Any) -> Any:
        arguments = signature.bind(*args, **kwargs).arguments
        for name, dim in dims.items():
            value = arguments.get(name)
            for tensor in value if isinstance(value, tuple | list) else (value,):
                if isinstance(tensor, torch.Tensor):
                    # A guard on a marked dimension adds a graph set here and
                    # raises under mark_dynamic. Inductor's lowering of the
                    # SDPA backward guards on `S % 8`.
                    torch._dynamo.maybe_mark_dynamic(tensor, dim)
        return compiled(*args, **kwargs)

    return marked


def compile_blocks(
    blocks: Sequence[nn.Module], config: TorchCompileConfig, dynamic_dims: DynamicDims
) -> None:
    """Compile each block's forward and mark its dynamic dimensions in front of it.

    The marks run eagerly inside `block.forward`, after the module's forward
    pre-hooks. FSDP2's pre-forward hook replaces the inputs that require grad
    (`RegisterPostBackwardFunction`), and a mark set before it would be lost.
    Compile after checkpointing so that recomputation is inside the graph.
    """
    for block in blocks:
        forward = block.forward
        compiled = config.compile(forward)
        dims = dynamic_dims.get(type(block).__name__)
        block.forward = _marked(forward, compiled, dims) if dims else compiled


if __name__ == "__main__":
    from rich import print

    class Block(nn.Module):
        def forward(
            self, hidden_states: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]
        ) -> torch.Tensor:
            return hidden_states * rope[0] + rope[1]

    blocks = [Block(), Block()]
    check_dynamic_dims(blocks, {"Block": {"hidden_states": 1, "rope": 0}})
    for wrong, message in (
        ({"Blok": {"hidden_states": 1}}, "names no block class"),
        ({"Block": {"hidden": 1}}, "names no forward argument"),
    ):
        try:
            check_dynamic_dims(blocks, wrong)
        except ValueError as error:
            assert message in str(error), error
        else:
            raise AssertionError(f"{wrong} passed")

    # The marks reach the tensors a hook put in place of the caller's, a tuple
    # element by element, and nothing else. Compilation itself needs a compiler
    # and is checked on a GPU.
    marks: list[tuple[int, int]] = []
    replaced = torch.zeros(2, 5, 4)

    def record(tensor: torch.Tensor, dim: int) -> None:
        marks.append((id(tensor), dim))

    def replace(module: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
        return (replaced, *args[1:])

    block = blocks[0]
    block.register_forward_pre_hook(replace)
    plain = block.forward
    block.forward = _marked(plain, plain, {"hidden_states": 1, "rope": 0})
    rope = (torch.ones(5, 4), torch.ones(5, 4))
    original = torch._dynamo.maybe_mark_dynamic
    torch._dynamo.maybe_mark_dynamic = record
    try:
        block(torch.ones(2, 5, 4), rope=rope)
    finally:
        torch._dynamo.maybe_mark_dynamic = original
    assert marks == [(id(replaced), 1), (id(rope[0]), 0), (id(rope[1]), 0)], marks
    print("[green]dynamic_dims validation and marks behind forward hooks ok[/green]")
