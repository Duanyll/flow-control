"""Find a model's repeated blocks and recompute them during backward."""

import functools
from collections.abc import Callable, Sequence
from typing import Any, Literal

import torch
from torch import nn

CheckpointingPolicy = Literal["none", "block"]
"""`block` recomputes each block's activations in backward instead of keeping them."""


def find_blocks(model: nn.Module, names: Sequence[str]) -> list[nn.Module]:
    """Outermost modules of the named classes, including those of full variant copies.

    The same list is the unit of activation checkpointing and of FSDP2 sharding.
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


def checkpoint_blocks(blocks: Sequence[nn.Module], run: Callable[..., Any]) -> None:
    """Route each block's forward through `run(forward, *args, **kwargs)` under grad.

    Wrap after every copy of the model exists. A wrapper that `copy.deepcopy`
    carried to another module would keep calling the block it was made for.
    """
    for block in blocks:
        forward = block.forward

        @functools.wraps(forward)
        def checkpointed(
            *args: Any, _forward: Callable[..., Any] = forward, **kwargs: Any
        ) -> Any:
            if not torch.is_grad_enabled():
                return _forward(*args, **kwargs)
            return run(_forward, *args, **kwargs)

        block.forward = checkpointed


if __name__ == "__main__":
    from rich import print
    from torch.utils.checkpoint import checkpoint

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner = nn.Linear(4, 4)
            self.calls = 0

        def forward(self, x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
            self.calls += 1
            return x + self.inner(x) * scale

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

    torch.manual_seed(0)
    first, second, copied = Block(), Outer(), Block()
    model = Model(first, second, copied)
    x = torch.randn(2, 4)
    model(x).square().sum().backward()
    plain = [p.grad.clone() for p in model.layers.parameters() if p.grad is not None]
    model.zero_grad()

    found = find_blocks(model, ["Block", "Outer"])
    assert found == [first, second, copied]
    checkpoint_blocks(
        found, lambda fn, *a, **k: checkpoint(fn, *a, use_reentrant=False, **k)
    )
    before = first.calls
    model(x).square().sum().backward()
    # One forward and one recomputation in backward.
    assert first.calls == before + 2
    grads = [p.grad for p in model.layers.parameters() if p.grad is not None]
    assert all(torch.equal(a, b) for a, b in zip(plain, grads, strict=True))
    with torch.no_grad():
        model(x)
    assert first.calls == before + 3
    print("[green]outermost block discovery and checkpointed forwards ok[/green]")
