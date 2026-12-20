"""FLUX.1 velocity and shape-aware batching for packed T2I latents."""

from __future__ import annotations

from typing import Any, ClassVar, Literal, cast

import torch
from einops import rearrange
from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry

from ...dit import DenseDiT, collate
from ...loader import ModelLoader
from ...slots import Targets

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


def grid(size: tuple[int, int]) -> tuple[int, int]:
    """Rows and columns of packed tokens of an image of `size` pixels: VAE
    stride 8 and 2x2 packing."""
    height, width = size
    return height // 16, width // 16


def image_ids(
    tokens: tuple[int, int],
    index: int = 0,
    offset: tuple[int, int] = (0, 0),
    device: torch.device | None = None,
) -> Tensor:
    """fp32 `[h * w, 3]` rotary positions (index, row, column) of a grid of
    packed tokens, its rows and columns shifted by `offset`."""
    h, w = tokens
    ids = torch.zeros((h, w, 3), device=device)
    ids[..., 0] = index
    ids[..., 1] = torch.arange(h, device=device)[:, None] + offset[0]
    ids[..., 2] = torch.arange(w, device=device) + offset[1]
    return rearrange(ids, "h w c -> (h w) c")


@actor_registry.register("flux1")
class Flux1DiT(DenseDiT):
    """The conditioning schemes on the same transformer override
    `_hidden_states` for what the image stream reads and, when they add
    tokens, `_image_ids` for where those tokens sit."""

    type: Literal["flux1"] = "flux1"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="black-forest-labs/FLUX.1-dev", subfolder="transformer"
    )
    guidance: float = 3.5
    runtime_fields: ClassVar[frozenset[str]] = DenseDiT.runtime_fields | {"guidance"}
    lora_target_modules: ClassVar[Targets] = _LORA_TARGETS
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

    def _zeros(self, *shape: int) -> Tensor:
        return torch.zeros(shape, device=self.device, dtype=self.loader.dtype)

    def _padding(self) -> Row:
        """One image token and one text token visit every FLUX block."""
        model = cast(Any, self.selected_model)
        cfg = model.config
        return Row(
            image_size=(16, 16),
            sigma=0.5,
            noisy_latents=self._zeros(1, 1, model.out_channels),
            prompt_embeds=self._zeros(1, 1, cfg["joint_attention_dim"]),
            pooled_prompt_embeds=self._zeros(1, cfg["pooled_projection_dim"]),
        )

    def _hidden_states(self, rows: list[Row], x: Tensor) -> Tensor:
        """The image stream of the forward, `x`'s tokens first. The velocity
        covers those."""
        return x

    def _image_ids(self, row: Row, device: torch.device) -> Tensor:
        """fp32 positions of the tokens `_hidden_states` returns."""
        return image_ids(grid(row["image_size"]), device=device)

    def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
        model = cast(Any, self.selected_model)
        dtype = x.dtype
        first = rows[0]
        hidden = self._hidden_states(rows, x)
        text = collate(rows, "prompt_embeds", dtype)
        txt_ids = first.get("txt_ids")
        if txt_ids is None:
            txt_ids = text.new_zeros((text.shape[1], 3))
        img_ids = first.get("img_ids")
        if img_ids is None:
            img_ids = self._image_ids(first, x.device)
            if len(img_ids) != hidden.shape[1]:
                raise ValueError(
                    f"A row of image_size {tuple(first['image_size'])} places "
                    f"{len(img_ids)} image tokens, the forward has {hidden.shape[1]}"
                )

        guided = model.config["guidance_embeds"]
        guidance = x.new_full((len(rows),), self.guidance) if guided else None
        output = model(
            hidden_states=hidden,
            timestep=sigma.to(dtype),
            guidance=guidance,
            pooled_projections=collate(rows, "pooled_prompt_embeds", dtype),
            encoder_hidden_states=text,
            txt_ids=txt_ids.to(dtype=dtype),
            img_ids=img_ids.to(dtype=dtype),
            return_dict=False,
        )[0]
        return output[:, : x.shape[1]]
