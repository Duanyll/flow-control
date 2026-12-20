"""The vendored HiDream-O1 transformer, with rotary tables a seed checkpoint carries."""

from typing import Any

import torch
from torch import Tensor

from flow_control.third_party.hidream_o1.qwen3_vl_transformers import (
    Qwen3VLForConditionalGeneration,
)


class HiDreamO1Transformer(Qwen3VLForConditionalGeneration):
    """Persistent rotary tables in exact fp32, and a vision tower a mesh always visits.

    Upstream registers both rotary `inv_freq` tables non-persistent and keeps
    the text rotary's `original_inv_freq`, the table its forward reads, as a
    plain attribute. A seed checkpoint would lack all three, so a skeleton after
    `to_empty` would rotate by garbage. Here they are persistent buffers. The
    release's files lack them too: transformers' `from_pretrained` builds on
    meta and restores only the text table, so every load recomputes them.
    """

    _skip_layerwise_casting_patterns = ("t_embedder",)
    """Under `storage_dtype` a layer rests in fp8 between forwards. The time
    embedder casts its input to its first layer's weight dtype, so it keeps
    its own. The vision patch embedder does the same, and every model skips it."""

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        text, vision = self._rotaries()
        text.register_buffer("inv_freq", text.inv_freq, persistent=True)
        table = text.original_inv_freq
        del text.original_inv_freq  # a plain attribute aliasing inv_freq
        text.register_buffer("original_inv_freq", table.clone(), persistent=True)
        vision.register_buffer("inv_freq", vision.inv_freq, persistent=True)

    def _rotaries(self) -> tuple[Any, Any]:
        return self.model.language_model.rotary_emb, self.model.visual.rotary_pos_emb

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
        model = super().from_pretrained(*args, **kwargs)
        model.restore_rope_tables()
        return model

    def restore_rope_tables(self) -> None:
        """Recompute the three tables in fp32, each on its buffer's device."""
        text, vision = self._rotaries()
        with torch.device("cpu"):
            table, _ = text.rope_init_fn(text.config, None)
            # Qwen3VLVisionRotaryEmbedding at its default theta: dim / 2 entries.
            dim = vision.inv_freq.shape[0] * 2
            exponent = torch.arange(0, dim, 2, dtype=torch.float32) / dim
            vision_table = 1.0 / (10000.0**exponent)
        for owner, name, value in (
            (text, "inv_freq", table),
            (text, "original_inv_freq", table.clone()),
            (vision, "inv_freq", vision_table),
        ):
            device = owner.get_buffer(name).device
            owner.register_buffer(name, value.float().to(device), persistent=True)

    def forward(self, *args: Any, visit_vision: bool = False, **kwargs: Any) -> Any:
        """`visit_vision` first runs the vision tower on a dummy input and drops
        its output: on a mesh every rank must reach the same FSDP units, and a
        no-grad forward without `pixel_values` would skip the vision blocks.
        Under grad the upstream forward runs the same dummy itself."""
        if visit_vision:
            self._dummy_vision(kwargs["vinputs"])
        return super().forward(*args, **kwargs)

    def _dummy_vision(self, like: Tensor) -> None:
        """Upstream's t2i dummy: one merged token of zeros."""
        model: Any = self.model
        embed = model.visual.patch_embed
        frames, merge = embed.temporal_patch_size, model.visual.spatial_merge_size
        width = embed.in_channels * frames * embed.patch_size**2
        pixels = like.new_zeros(frames * merge * merge, width)
        model.get_image_features(
            pixels, torch.tensor([[frames, merge, merge]], device=like.device)
        )
