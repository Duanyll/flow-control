"""FLUX.1 velocity and shape-aware batching for packed T2I latents."""

from itertools import groupby
from typing import Any, ClassVar, Literal, cast

import torch
import torch.distributed as dist
from einops import rearrange
from pydantic import PrivateAttr
from torch import Tensor, nn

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
class Flux1DiT(DiT):
    type: Literal["flux1"] = "flux1"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="black-forest-labs/FLUX.1-dev", subfolder="transformer"
    )
    guidance: float = 3.5
    lora_target_modules: ClassVar[tuple[str, ...]] = _LORA_TARGETS
    _guided: bool = PrivateAttr(default=False)
    condition_keys: ClassVar[frozenset[str]] = frozenset(
        {"prompt_embeds", "pooled_prompt_embeds", "txt_ids", "img_ids"}
    )

    def build_model(self, meta: bool) -> nn.Module:
        from diffusers import FluxTransformer2DModel

        model = (
            self.loader.skeleton(FluxTransformer2DModel)
            if meta
            else self.loader.build(FluxTransformer2DModel)
        )
        self._guided = model.config["guidance_embeds"]
        if self.learn and self.learn.gradient_checkpointing:
            # One loss can span multiple LoRA slots. Each block must recompute
            # under its own forward's selector, independent of backward order.
            model.enable_gradient_checkpointing(self.pinned_checkpoint())
        return model

    def _padding(self) -> Row:
        """One image token and one text token visit every FLUX block."""
        cfg = cast(Any, self.model).config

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

    def forward_batch(self, rows: list[Row]) -> list[Tensor]:
        groups = [list(group) for _, group in groupby(rows, key=_layout)]
        mesh = self.mesh
        count = len(groups)
        if mesh is not None:
            length = torch.tensor(count, device=self.device)
            dist.all_reduce(length, op=dist.ReduceOp.MAX, group=mesh.get_group())
            count = int(length.item())
        outputs = []
        for i in range(count):
            batch = groups[i] if i < len(groups) else [self._padding()]
            y = self._predict(batch)
            if mesh is not None and torch.is_grad_enabled():
                # Keep every rank's backward in reverse launch order. An empty
                # sum is zero even if the padding output would have been NaN.
                self._tail = y[:0].sum()
            if i < len(groups):
                outputs.extend(y.split(1))
        return outputs

    def _predict(self, rows: list[Row]) -> Tensor:
        model = self.selected_model
        dtype = self.loader.dtype
        if model is not self.model:
            dtype = torch.float32
        elif self.trainable and self.learn and self.learn.trainable_dtype is not None:
            dtype = self.learn.trainable_dtype

        def batch(field: str) -> Tensor:
            values = [row[field] for row in rows]
            return (torch.cat(values) if len(values) > 1 else values[0]).to(dtype=dtype)

        first = rows[0]
        x = batch("noisy_latents")
        if self._tail is not None and torch.is_grad_enabled():
            x = x + self._tail.to(x.dtype)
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
        output = model(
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
