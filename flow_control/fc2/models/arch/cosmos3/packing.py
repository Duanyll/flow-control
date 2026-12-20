"""One row's joint sequence as the Cosmos3 transformer reads it.

The prompt's token ids form a causal prefix, the understanding (und) stream;
the image tokens follow as the generation stream. Positions are 3D mRoPE ids:
text shares one increasing id on all three axes; the image sits at one time id
past the text plus the modality margin, its rows and columns restarting at 0.
"""

from dataclasses import dataclass
from typing import Any, Self

import torch
from einops import repeat
from torch import Tensor


def text_positions(length: int, device: torch.device) -> Tensor:
    """`[3, length]` mRoPE ids of a text prefix."""
    return repeat(torch.arange(length, device=device), "n -> 3 n")


def vision_positions(
    grid: tuple[int, int], offset: int, device: torch.device
) -> Tensor:
    """`[3, h * w]` mRoPE ids of a single-frame token grid at time id `offset`."""
    h, w = grid
    rows = repeat(torch.arange(h, device=device), "h -> (h w)", w=w)
    cols = repeat(torch.arange(w, device=device), "w -> (h w)", h=h)
    return torch.stack([torch.full_like(rows, offset), rows, cols])


@dataclass(frozen=True)
class Cosmos3Pack:
    """Everything about one row's sequence that does not vary with sigma.

    `transformer_kwargs(cached=False)` covers `[text | image]`. A forward that
    replays the text stream's keys and values from a cache takes
    `transformer_kwargs(cached=True)`: no text, and a sequence that starts at
    the first image token.
    """

    input_ids: Tensor
    text_indexes: Tensor
    position_ids: Tensor
    und_len: int
    sequence_length: int
    token_shape: tuple[int, int, int]
    vision_sequence_indexes: Tensor
    vision_mse_loss_indexes: Tensor
    noisy_frame_indexes: Tensor
    vision_position_ids: Tensor

    @classmethod
    def build(cls, input_ids: Tensor, grid: tuple[int, int], margin: int) -> Self:
        """The sequence of one prompt's ids (any shape) and one image of `grid`
        tokens, height by width. `margin` is the config's
        `unified_3d_mrope_temporal_modality_margin`."""
        ids = input_ids.reshape(-1)
        device = ids.device
        und_len = ids.numel()
        count = grid[0] * grid[1]
        vision = vision_positions(grid, und_len + margin, device)
        indexes = torch.arange(und_len, und_len + count, device=device)
        return cls(
            input_ids=ids,
            text_indexes=torch.arange(und_len, device=device),
            position_ids=torch.cat([text_positions(und_len, device), vision], dim=1),
            und_len=und_len,
            sequence_length=und_len + count,
            token_shape=(1, *grid),
            vision_sequence_indexes=indexes,
            # Text to image denoises its single latent frame in full.
            vision_mse_loss_indexes=indexes,
            noisy_frame_indexes=torch.zeros(1, device=device, dtype=torch.long),
            vision_position_ids=vision,
        )

    @property
    def vision_tokens(self) -> int:
        return self.sequence_length - self.und_len

    def transformer_kwargs(self, cached: bool = False) -> dict[str, Any]:
        """The sequence arguments of `Cosmos3OmniTransformer.forward`."""
        if not cached:
            return {
                "input_ids": self.input_ids,
                "text_indexes": self.text_indexes,
                "position_ids": self.position_ids,
                "und_len": self.und_len,
                "sequence_length": self.sequence_length,
                "vision_sequence_indexes": self.vision_sequence_indexes,
                "vision_mse_loss_indexes": self.vision_mse_loss_indexes,
            }
        return {
            "input_ids": self.input_ids[:0],
            "text_indexes": self.text_indexes[:0],
            "position_ids": self.vision_position_ids,
            "und_len": 0,
            "sequence_length": self.vision_tokens,
            "vision_sequence_indexes": self.vision_sequence_indexes - self.und_len,
            "vision_mse_loss_indexes": self.vision_mse_loss_indexes - self.und_len,
        }


if __name__ == "__main__":
    from rich import print

    margin = 100
    pack = Cosmos3Pack.build(torch.tensor([[7, 8, 9, 10, 11]]), (2, 3), margin)
    assert pack.und_len == 5 and pack.sequence_length == 11 and pack.vision_tokens == 6
    assert pack.token_shape == (1, 2, 3) and pack.input_ids.tolist() == [
        7,
        8,
        9,
        10,
        11,
    ]
    # Text ids on every axis, then the grid at one time id past the margin.
    assert pack.position_ids.tolist() == [
        [0, 1, 2, 3, 4, 105, 105, 105, 105, 105, 105],
        [0, 1, 2, 3, 4, 0, 0, 0, 1, 1, 1],
        [0, 1, 2, 3, 4, 0, 1, 2, 0, 1, 2],
    ]
    assert pack.vision_sequence_indexes.tolist() == list(range(5, 11))
    assert torch.equal(pack.vision_mse_loss_indexes, pack.vision_sequence_indexes)
    assert pack.text_indexes.tolist() == list(range(5))
    assert pack.noisy_frame_indexes.tolist() == [0]
    assert all(
        t.dtype == torch.long
        for t in (pack.position_ids, pack.text_indexes, pack.vision_sequence_indexes)
    )
    full, cached = pack.transformer_kwargs(), pack.transformer_kwargs(cached=True)
    assert full["und_len"] == 5 and full["sequence_length"] == 11
    # A replayed text prefix leaves the image alone, its positions unchanged.
    assert cached["input_ids"].numel() == cached["text_indexes"].numel() == 0
    assert cached["und_len"] == 0 and cached["sequence_length"] == 6
    assert torch.equal(cached["position_ids"], pack.position_ids[:, 5:])
    assert cached["vision_sequence_indexes"].tolist() == list(range(6))
    assert cached["vision_mse_loss_indexes"].tolist() == list(range(6))
    print("[green]Cosmos3 pack: positions, indexes and the cached sequence ok[/green]")
