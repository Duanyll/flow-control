"""The packed latent layout that DiT actors, presets and objectives share."""

from collections.abc import Iterable
from typing import Any

import torch
from einops import rearrange
from torch import Tensor

from flow_control.fc2.runtime import Row


def pack(latents: Tensor, patch: int) -> Tensor:
    """`[b, c, h, w]` latents to `[b, tokens, c * patch * patch]`, channel first within a token."""
    return rearrange(
        latents, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch
    )


def unpack(latents: Tensor, grid: tuple[int, int], patch: int) -> Tensor:
    """The inverse of `pack`. `grid` is the latent height and width before patching."""
    h, w = grid
    return rearrange(
        latents,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=h // patch,
        w=w // patch,
        ph=patch,
        pw=patch,
    )


def sample_posterior(latents: Tensor, generator: torch.Generator) -> Tensor:
    """Draw once from a stored `[2, ...]` (mean, std) posterior. Other shapes pass through.

    The draw stays in fp32. In bf16, `std * eps` is below the resolution of
    `mean` for every VAE except FLUX.2's and the draw would collapse to the mean.
    """
    if latents.shape[0] != 2:
        return latents
    mean, std = latents[:1].float(), latents[1:].float()
    eps = torch.randn(
        mean.shape, generator=generator, device=mean.device, dtype=torch.float32
    )
    return mean + std * eps


def sample_posteriors(
    row: Row, fields: Iterable[str], generator: torch.Generator
) -> Row:
    """Draw every stored posterior among `fields` once, in order. Call per use
    of a cached row, with a generator on the row's device keyed by the use.

    A tuple, such as `reference_latents`, is drawn element by element. Fields
    the row lacks are skipped.
    """

    def draw(value: Any) -> Any:
        if isinstance(value, Tensor):
            return sample_posterior(value, generator)
        if isinstance(value, tuple):
            return tuple(draw(item) for item in value)
        return value

    return row | {key: draw(row[key]) for key in fields if key in row}


if __name__ == "__main__":
    from rich import print

    x = torch.arange(2 * 3 * 4 * 6, dtype=torch.float32).reshape(2, 3, 4, 6)
    tokens = pack(x, 2)
    assert tokens.shape == (2, 6, 12)
    # One token holds its 2x2 patch channel by channel.
    assert tokens[0, 0].tolist() == [0, 1, 6, 7, 24, 25, 30, 31, 48, 49, 54, 55]
    assert torch.equal(unpack(tokens, (4, 6), 2), x)

    posterior = torch.stack([torch.full((4, 8), 3.0), torch.full((4, 8), 0.5)])
    draw = sample_posterior(posterior, torch.Generator().manual_seed(0))
    again = sample_posterior(posterior, torch.Generator().manual_seed(0))
    assert draw.shape == (1, 4, 8) and torch.equal(draw, again)
    assert 0.3 < draw.std().item() < 0.7 and abs(draw.mean().item() - 3) < 0.3
    assert sample_posterior(draw, torch.Generator()) is draw

    # Fields draw in the order given, a tuple element by element; a drawn
    # field, an unlisted one and a missing one are left as they are.
    stored = Row(
        clean_latents=posterior,
        reference_latents=(posterior * 2, draw, posterior),
        other=posterior,
    )
    fields = ("clean_latents", "reference_latents", "absent")
    drawn = sample_posteriors(stored, fields, torch.Generator().manual_seed(1))
    generator = torch.Generator().manual_seed(1)
    expected = [sample_posterior(posterior, generator)]
    expected += [sample_posterior(posterior * 2, generator), draw]
    expected += [sample_posterior(posterior, generator)]
    assert torch.equal(drawn["clean_latents"], expected[0])
    assert all(
        torch.equal(a, b)
        for a, b in zip(drawn["reference_latents"], expected[1:], strict=True)
    )
    assert drawn["other"] is posterior and "absent" not in drawn
    assert stored["clean_latents"] is posterior  # the stored row is unchanged
    print("[green]pack/unpack round trip and seeded posterior draws ok[/green]")
