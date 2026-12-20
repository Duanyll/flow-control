"""Find a model's repeated blocks and recompute them during backward."""

import functools
from collections.abc import Callable, Sequence
from typing import Any, Literal

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

CheckpointingPolicy = Literal["none", "block", "selective"]
"""`block` recomputes each block's activations in backward instead of keeping
them. `selective` also keeps what the attention kernels return, so backward
recomputes everything but the attention."""

SDPA_BACKENDS = (None, "native", "_native_flash", "_native_efficient", "_native_cudnn")
"""Diffusers attention backends whose kernel is one of `sdpa_ops`."""


def sdpa_ops() -> list[Any]:
    """The kernels behind `scaled_dot_product_attention`. `selective` keeps
    their outputs: the attention result and its logsumexp."""
    aten = torch.ops.aten
    return [
        aten._scaled_dot_product_flash_attention.default,
        aten._scaled_dot_product_efficient_attention.default,
        aten._scaled_dot_product_cudnn_attention.default,
        aten._scaled_dot_product_flash_attention_for_cpu.default,
    ]


def find_blocks(model: nn.Module, names: Sequence[str]) -> list[nn.Module]:
    """Outermost modules of the named classes, including those of full variant copies.

    The same list is the unit of activation checkpointing, of compilation and
    of FSDP2 sharding.
    """
    blocks: list[nn.Module] = []
    inside: tuple[str, ...] = ()
    for path, module in model.named_modules():  # parents before children
        if type(module).__name__ in names and not path.startswith(inside):
            blocks.append(module)
            inside += (path + ".",)
    if not blocks:
        raise ValueError(
            f"{type(model).__name__} has no modules of the block classes {list(names)}"
        )
    return blocks


def _checkpointed(
    forward: Callable[..., Any], run: Callable[..., Any], options: dict[str, Any]
) -> Callable[..., Any]:
    @functools.wraps(forward)
    def checkpointed(*args: Any, **kwargs: Any) -> Any:
        if not torch.is_grad_enabled():
            return forward(*args, **kwargs)
        return run(forward, *args, **options, **kwargs)

    return checkpointed


def checkpoint_blocks(
    blocks: Sequence[nn.Module],
    run: Callable[..., Any] | None = None,
    keep: Sequence[Any] | None = None,
) -> None:
    """Route each block's forward through a non-reentrant checkpoint under grad.

    `run(forward, *args, **kwargs)` stands in for the checkpoint call of an
    eager block, which must recompute under the variant of its forward
    (`VariantsMixin.pinned_checkpoint`). None is the plain checkpoint, for a
    block that is compiled next: its recomputation is part of the compiled
    backward of the graph the forward selected, and a `ContextVar.set` would
    break that graph. `keep` lists the operators whose outputs are saved
    instead of recomputed.

    Wrap after every copy of the model exists. A wrapper that `copy.deepcopy`
    carried to another module would keep calling the block it was made for.
    """
    options: dict[str, Any] = {}
    if run is None:
        run = checkpoint
        options["use_reentrant"] = False
    if keep is not None:
        # Dynamo traces this partial. It does not trace an explicit noop_context_fn.
        options["context_fn"] = functools.partial(
            create_selective_checkpoint_contexts, list(keep)
        )
    for block in blocks:
        block.forward = _checkpointed(block.forward, run, options)


if __name__ == "__main__":
    from rich import print
    from torch.nn import functional as F
    from torch.utils._python_dispatch import TorchDispatchMode

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner = nn.Linear(4, 4)
            self.calls = 0

        def forward(self, x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
            self.calls += 1
            heads = self.inner(x).unflatten(-1, (2, 2)).transpose(1, 2)
            attention = F.scaled_dot_product_attention(heads, heads, heads)
            return x + attention.transpose(1, 2).flatten(-2) * scale

    class Outer(Block):
        """A block class nested in itself is one unit."""

        def __init__(self) -> None:
            super().__init__()
            self.child = Block()

    class Model(nn.Module):
        def __init__(self, first: Block, second: Outer, copied: Block) -> None:
            super().__init__()
            self.layers = nn.ModuleList([first, second])
            self.variants = nn.ModuleDict({"copy": nn.ModuleList([copied])})

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x, scale=0.5)
            return x

    def build() -> tuple[Model, Block]:
        torch.manual_seed(0)
        first, second, copied = Block(), Outer(), Block()
        model = Model(first, second, copied)
        assert find_blocks(model, ["Block", "Outer"]) == [first, second, copied]
        return model, first

    def gradients(model: Model) -> list[torch.Tensor]:
        model(x).square().sum().backward()
        return [p.grad for p in model.layers.parameters() if p.grad is not None]

    x = torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(1))
    plain = gradients(build()[0])

    attention_calls: list[bool] = []

    class Count(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func: Any,
            types: Any,
            args: tuple[Any, ...] = (),
            kwargs: dict[str, Any] | None = None,
        ) -> Any:
            if func in sdpa_ops():
                attention_calls.append(torch.is_grad_enabled())
            return func(*args, **(kwargs or {}))

    for keep, recomputed in ((None, 2), (sdpa_ops(), 0)):
        model, first = build()
        checkpoint_blocks(find_blocks(model, ["Block", "Outer"]), keep=keep)
        attention_calls.clear()
        with Count():
            grads = gradients(model)
        # One forward and one recomputation of each block in backward.
        assert first.calls == 2
        assert all(torch.equal(a, b) for a, b in zip(plain, grads, strict=True))
        # The forward ran the kernel twice. `selective` never ran it again.
        assert len(attention_calls) == 2 + recomputed, attention_calls
        with torch.no_grad():
            model(x)
        assert first.calls == 3
    print("[green]outermost blocks; block and selective recomputation ok[/green]")
