"""FLUX.1 with a control image's latents after the generated image's tokens,
at the same positions (PhotoDoodle)."""

from __future__ import annotations

from typing import ClassVar, Literal

import torch
from einops import repeat
from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry

from ...dit import collate
from .base import Flux1DiT


@actor_registry.register("flux1_n_concat")
class Flux1NConcatDiT(Flux1DiT):
    """`control_latents` has the generated image's size and rotary positions."""

    type: Literal["flux1_n_concat"] = "flux1_n_concat"
    condition_keys: ClassVar[frozenset[str]] = Flux1DiT.condition_keys | {
        "control_latents"
    }

    def _padding(self) -> Row:
        row = super()._padding()
        return row | {"control_latents": torch.zeros_like(row["noisy_latents"])}

    def _hidden_states(self, rows: list[Row], x: Tensor) -> Tensor:
        return torch.cat([x, collate(rows, "control_latents", x.dtype)], dim=1)

    def _image_ids(self, row: Row, device: torch.device) -> Tensor:
        return repeat(super()._image_ids(row, device), "n d -> (r n) d", r=2)
