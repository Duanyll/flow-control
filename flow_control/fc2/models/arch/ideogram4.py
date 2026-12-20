"""Ideogram 4 with separate conditional and image-only diffusers weights."""

from __future__ import annotations

from typing import Any, ClassVar, Literal, cast

import torch
from einops import rearrange
from torch import Tensor, nn
from torch.nn import functional as F

from flow_control.fc2.runtime import Row, actor_registry

from ..dit import DenseDiT, collate
from ..loader import ModelLoader


@actor_registry.register("ideogram4")
class Ideogram4DiT(DenseDiT):
    """An independently loaded 'uncond' model and all its copies see image tokens only."""

    type: Literal["ideogram4"] = "ideogram4"
    condition_keys: ClassVar[frozenset[str]] = frozenset({"prompt_embeds"})
    lora_target_modules: ClassVar[tuple[str, ...]] = (
        "to_q",
        "to_k",
        "to_v",
        "to_out.0",
    )

    def model_class(self) -> type[Any]:
        from diffusers import Ideogram4Transformer2DModel

        return Ideogram4Transformer2DModel

    def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
        model = super().build_model(loader, meta)
        # Diffusers regenerates this constant in __init__. A meta skeleton
        # followed by to_empty would lose it unless the seed carries it.
        rope = model.get_submodule("rotary_emb")
        rope.register_buffer("inv_freq", rope.get_buffer("inv_freq"))
        return model

    @property
    def image_only(self) -> bool:
        return self.origin(self.active_variant) == "uncond"

    def _layout(self, row: Row) -> tuple:
        return tuple(row["image_size"]), 0 if self.image_only else row[
            "prompt_embeds"
        ].shape[1]

    def _padding(self) -> Row:
        cfg = cast(Any, self.selected_model).config
        return Row(
            image_size=(16, 16),
            sigma=0.5,
            noisy_latents=torch.zeros(1, 1, cfg["in_channels"], device=self.device),
            prompt_embeds=torch.zeros(
                1, 1, cfg["llm_features_dim"], device=self.device
            ),
        )

    def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
        from diffusers.models.transformers.transformer_ideogram4 import (
            IMAGE_POSITION_OFFSET,
            LLM_TOKEN_INDICATOR,
            OUTPUT_IMAGE_INDICATOR,
        )

        model = self.selected_model
        batch, pixels, _ = x.shape
        height, width = rows[0]["image_size"]
        h, w = height // 16, width // 16
        if h * w != pixels:
            raise ValueError(
                f"Expected {h * w} image tokens for {(height, width)}, got {pixels}"
            )

        x = rearrange(x, "b n (c h w) -> b n (h w c)", h=2, w=2)
        if self.image_only:
            length = 0
            features = x.new_zeros(
                batch, pixels, cast(Any, model).config["llm_features_dim"]
            )
        else:
            text = collate(rows, "prompt_embeds", x.dtype)
            length = text.shape[1]
            features = F.pad(text, (0, 0, 0, pixels))
            x = F.pad(x, (0, 0, length, 0))

        positions = torch.full(
            (length + pixels, 3),
            IMAGE_POSITION_OFFSET,
            device=x.device,
            dtype=torch.long,
        )
        positions[:length] = torch.arange(length, device=x.device)[:, None]
        grid = rearrange(positions[length:], "(h w) c -> h w c", h=h)
        grid[:, :, 1] += torch.arange(h, device=x.device)[:, None]
        grid[:, :, 2] += torch.arange(w, device=x.device)
        indicators = torch.full(
            (batch, length + pixels),
            OUTPUT_IMAGE_INDICATOR,
            device=x.device,
            dtype=torch.long,
        )
        indicators[:, :length] = LLM_TOKEN_INDICATOR
        # Ideogram predicts motion toward clean data, with time increasing from noise.
        y = model(
            hidden_states=x,
            timestep=(1 - sigma).to(x.dtype),
            encoder_hidden_states=features,
            position_ids=positions.expand(batch, -1, -1),
            segment_ids=torch.ones_like(indicators),
            indicator=indicators,
            return_dict=False,
        )[0]
        return rearrange(-y[:, length:], "b n (h w c) -> b n (c h w)", h=2, w=2)
