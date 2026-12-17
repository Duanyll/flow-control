"""FLUX.1 velocity and shape-aware batching for packed T2I latents."""

from itertools import groupby
from typing import ClassVar, Literal

import torch
from einops import rearrange
from pydantic import PrivateAttr
from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry

from .dit import DiT
from .loader import ModelLoader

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


def _layout(row: Row) -> tuple:
    # FLUX shares 2D rotary IDs across the batch. Explicit overrides must
    # actually be shared, or splitting the batch silently changes positions.
    return (
        tuple(row["image_size"]),
        row["prompt_embeds"].shape,
        id(row.get("img_ids")),
        id(row.get("txt_ids")),
    )


@actor_registry.register("flux1")
class Flux1(DiT):
    type: Literal["flux1"] = "flux1"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="black-forest-labs/FLUX.1-dev", subfolder="transformer"
    )
    guidance: float = 3.5
    _guided: bool = PrivateAttr(default=False)
    condition_keys: ClassVar[frozenset[str]] = frozenset(
        {"prompt_embeds", "pooled_prompt_embeds", "txt_ids", "img_ids"}
    )

    def load(self) -> None:
        from diffusers import FluxTransformer2DModel

        model = self.loader.build(FluxTransformer2DModel)
        self._guided = model.config["guidance_embeds"]
        self.setup_learning(model, _LORA_TARGETS)
        if self.learn and self.learn.gradient_checkpointing:
            model.enable_gradient_checkpointing()

    def forward_batch(self, mode: str, rows: list[Row]) -> list[Tensor]:
        outputs = []
        for _, group in groupby(rows, key=_layout):
            outputs.extend(self._predict(list(group)).split(1))
        return outputs

    def _predict(self, rows: list[Row]) -> Tensor:
        dtype = self.loader.dtype

        def batch(field: str) -> Tensor:
            values = [row[field] for row in rows]
            return (torch.cat(values) if len(values) > 1 else values[0]).to(dtype=dtype)

        first = rows[0]
        x = batch("noisy_latents")
        text = batch("prompt_embeds")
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

        times = [row["sigma"] for row in rows]
        if any(isinstance(t, Tensor) for t in times):
            sigma = torch.stack(
                [
                    torch.as_tensor(t, device=x.device, dtype=dtype).reshape(())
                    for t in times
                ]
            )
        else:
            sigma = torch.tensor(times, dtype=dtype).to(x.device, non_blocking=True)
        guidance = x.new_full((len(rows),), self.guidance) if self._guided else None
        output = self.model(
            hidden_states=x,
            timestep=sigma,
            guidance=guidance,
            pooled_projections=batch("pooled_prompt_embeds"),
            encoder_hidden_states=text,
            txt_ids=txt_ids.to(dtype=dtype),
            img_ids=img_ids.to(dtype=dtype),
            return_dict=False,
        )[0]
        return output.float()
