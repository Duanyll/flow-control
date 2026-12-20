"""FLUX.1 velocity and shape-aware batching for packed T2I latents."""

from __future__ import annotations

from typing import Any, ClassVar, Literal, cast

import torch
from einops import rearrange
from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry

from ...dit import DenseDiT, collate
from ...loader import ModelLoader

_LORA_TARGETS = (
    "attn.to_k",
    "attn.to_q",
    "attn.to_v",
    "attn.to_out.0",
    "attn.add_k_proj",
    "attn.add_q_proj",
    "attn.add_v_proj",
    "attn.to_add_out",
    "ff.net.0.proj",
    "ff.net.2",
    "ff_context.net.0.proj",
    "ff_context.net.2",
)


@actor_registry.register("flux1")
class Flux1DiT(DenseDiT):
    type: Literal["flux1"] = "flux1"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="black-forest-labs/FLUX.1-dev", subfolder="transformer"
    )
    guidance: float = 3.5
    runtime_fields: ClassVar[frozenset[str]] = DenseDiT.runtime_fields | {"guidance"}
    lora_target_modules: ClassVar[tuple[str, ...]] = _LORA_TARGETS
    condition_keys: ClassVar[frozenset[str]] = frozenset(
        {"prompt_embeds", "pooled_prompt_embeds", "txt_ids", "img_ids"}
    )

    def _layout(self, row: Row) -> tuple:
        # FLUX shares 2D rotary IDs across the batch. Explicit overrides must
        # actually be shared, or splitting the batch silently changes positions.
        return (
            tuple(row["image_size"]),
            row["prompt_embeds"].shape,
            id(row.get("img_ids")),
            id(row.get("txt_ids")),
        )

    def model_class(self) -> type[Any]:
        from diffusers import FluxTransformer2DModel

        return FluxTransformer2DModel

    def _padding(self) -> Row:
        """One image token and one text token visit every FLUX block."""
        cfg = cast(Any, self.selected_model).config

        def zeros(width: int) -> Tensor:
            return torch.zeros(
                (1, 1, width), device=self.device, dtype=self.loader.dtype
            )

        return Row(
            image_size=(16, 16),
            sigma=0.5,
            noisy_latents=zeros(cfg["in_channels"]),
            prompt_embeds=zeros(cfg["joint_attention_dim"]),
            pooled_prompt_embeds=zeros(cfg["pooled_projection_dim"]).squeeze(1),
        )

    def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
        model = self.selected_model
        dtype = x.dtype
        first = rows[0]
        text = collate(rows, "prompt_embeds", dtype)
        txt_ids = first.get("txt_ids")
        if txt_ids is None:
            txt_ids = text.new_zeros((text.shape[1], 3))
        img_ids = first.get("img_ids")
        if img_ids is None:
            height, width = first["image_size"]
            # VAE stride 8 and 2x2 packing.
            h, w = height // 16, width // 16
            if h * w != x.shape[1]:
                raise ValueError(
                    f"image_size {(height, width)} expects {h * w} packed latents, got {x.shape[1]}"
                )
            ids = x.new_zeros((h, w, 3))
            ids[..., 1] = torch.arange(h, device=x.device)[:, None]
            ids[..., 2] = torch.arange(w, device=x.device)
            img_ids = rearrange(ids, "h w c -> (h w) c")

        guided = cast(Any, model).config["guidance_embeds"]
        guidance = x.new_full((len(rows),), self.guidance) if guided else None
        output = model(
            hidden_states=x,
            timestep=sigma.to(dtype),
            guidance=guidance,
            pooled_projections=collate(rows, "pooled_prompt_embeds", dtype),
            encoder_hidden_states=text,
            txt_ids=txt_ids.to(dtype=dtype),
            img_ids=img_ids.to(dtype=dtype),
            return_dict=False,
        )[0]
        return output
