"""FLUX.1 Fill: the source latents and the inpainting mask beside each image token."""

from __future__ import annotations

from typing import ClassVar, Literal

import torch
from einops import rearrange
from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry

from ...dit import collate
from ...latents import pack
from ...loader import ModelLoader
from .base import Flux1DiT


@actor_registry.register("flux1_fill")
class Flux1FillDiT(Flux1DiT):
    """Each token reads its noisy latents, `inpaint_latents` and the `[1, H, W]`
    luminance `inpaint_mask` at full resolution: each 8 x 8 pixel block on the
    channel axis (white is regenerated), packed 2 x 2 like the latents."""

    type: Literal["flux1_fill"] = "flux1_fill"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="black-forest-labs/FLUX.1-Fill-dev",
        subfolder="transformer",
    )
    condition_keys: ClassVar[frozenset[str]] = Flux1DiT.condition_keys | {
        "inpaint_latents",
        "inpaint_mask",
    }

    def _padding(self) -> Row:
        row = super()._padding()
        return row | {
            "inpaint_latents": torch.zeros_like(row["noisy_latents"]),
            "inpaint_mask": self._zeros(1, *row["image_size"]),
        }

    def _hidden_states(self, rows: list[Row], x: Tensor) -> Tensor:
        mask = rearrange(
            collate(rows, "inpaint_mask", x.dtype),
            "b (h ph) (w pw) -> b (ph pw) h w",
            ph=8,
            pw=8,
        )
        latents = collate(rows, "inpaint_latents", x.dtype)
        return torch.cat([x, latents, pack(mask, 2)], dim=2)


if __name__ == "__main__":
    # A mask that is white in one 8 x 8 pixel block lands in the channels of
    # that block, in the token that covers it.
    from rich import print

    dit = Flux1FillDiT()
    mask = torch.zeros(1, 32, 48)
    mask[:, 8:16, 24:32] = 1  # pixel block (1, 3): token (0, 1), its (1, 1) patch
    x = torch.zeros(1, 6, 64)
    rows = [Row(inpaint_mask=mask, inpaint_latents=torch.ones(1, 6, 64))]
    hidden = dit._hidden_states(rows, x)
    assert hidden.shape == (1, 6, 384)
    assert hidden[..., 64:128].eq(1).all()
    channels = rearrange(hidden[..., 128:], "b n (c p) -> b n p c", p=4)
    assert channels[0, 1, 3].eq(1).all() and channels.sum() == 64
    print("[green]flux1_fill: mask blocks packed beside their tokens[/green]")
