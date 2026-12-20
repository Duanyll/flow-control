"""Ideogram 4: a conditional and an unconditional 9.3B single-stream DiT (asymmetric CFG)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar, Literal, cast

import torch
from einops import rearrange
from torch import Tensor, nn
from torch.nn import functional as F

from flow_control.fc2.runtime import Row, actor_registry

from ..dit import DenseDiT, collate
from ..loader import ModelLoader
from ..variants import FullVariant, Variant

IDEOGRAM4_REPO = "ideogram-ai/ideogram-4-fp8"


def diffusers_names(key: str, tensor: Tensor) -> Iterator[tuple[str, Tensor]]:
    """The official release keeps its module names: the fused `attention.qkv`
    is split into diffusers' `to_q` / `to_k` / `to_v`, `attention.o` is `to_out.0`."""
    if ".attention.qkv." in key:
        parts = zip(("to_q", "to_k", "to_v"), tensor.chunk(3, dim=0), strict=True)
        for name, part in parts:
            yield key.replace(".attention.qkv.", f".attention.{name}."), part
    else:
        yield key.replace(".attention.o.", ".attention.to_out.0."), tensor


@actor_registry.register("ideogram4")
class Ideogram4DiT(DenseDiT):
    """The conditional transformer as the base weights, the unconditional one
    as the full variant `uncond`.

    The official sampler is asymmetric CFG: the conditional transformer sees
    `[text | image]` in one sequence (text slots carry zero latents, image
    slots zero text features), the unconditional one the image tokens alone
    with zeroed text features. The origin of the active variant decides which,
    through aliases, clones and EMA, so the official guidance is
    `{"type": "cfg", "negative": {"type": "model", "variant": "uncond"},
    "negative_condition": "positive"}`.

    The model's time runs from 0 (noise) to 1 (data) and its velocity points
    at the data: it gets `1 - sigma` and its output is negated. Its packed
    channels are `(ph pw c)`-ordered and are permuted around the forward.
    Image positions are `(0, h, w) + IMAGE_POSITION_OFFSET`, text positions
    `arange(L)` on every axis; one segment, so the sequence is never padded.
    """

    type: Literal["ideogram4"] = "ideogram4"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id=IDEOGRAM4_REPO, subfolder="transformer"
    )
    variants: dict[str, Variant] = {
        "uncond": FullVariant(
            loader=ModelLoader(
                pretrained_model_id=IDEOGRAM4_REPO,
                subfolder="unconditional_transformer",
            )
        )
    }
    """A run that never samples the unconditional transformer, such as
    training, skips loading it with `{}`."""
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
        cls = self.model_class()
        if meta:
            model = loader.skeleton(cls)
        else:
            model = loader.build(cls, convert=diffusers_names)
        rope = model.get_submodule("rotary_emb")
        # The official package rounds the RoPE table to the weights' dtype
        # (`model.to(dtype)` before its fp8 linears go in); diffusers keeps it
        # in fp32. With image positions offset by 65536 the two give materially
        # different images, and the release's outputs come from the rounded
        # table. Diffusers registers it non-persistent: a meta skeleton
        # followed by to_empty would lose it unless the seed carries it.
        rope.register_buffer("inv_freq", rope.get_buffer("inv_freq").to(loader.dtype))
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


if __name__ == "__main__":
    import os
    from tempfile import TemporaryDirectory

    from diffusers import Ideogram4Transformer2DModel
    from rich import print
    from safetensors.torch import save_file

    actor = Ideogram4DiT()
    assert actor.origin("uncond") == "uncond" and actor.origin("default") == "base"
    assert actor.loader.subfolder == "transformer" and actor.loader.dequantize
    weight = torch.arange(6.0).view(3, 2)
    converted = dict(diffusers_names("layers.0.attention.qkv.weight", weight))
    assert [k.split(".")[-2] for k in converted] == ["to_q", "to_k", "to_v"]
    assert torch.equal(converted["layers.0.attention.to_v.weight"], weight[2:])
    assert dict(diffusers_names("layers.0.attention.o.weight", weight)) == {
        "layers.0.attention.to_out.0.weight": weight
    }

    # A tiny model in the release's layout: fp8 linear weights with per-row
    # scales, the fused qkv and the official output projection name.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        tiny = Ideogram4Transformer2DModel(
            in_channels=64,
            num_layers=1,
            attention_head_dim=16,
            num_attention_heads=2,
            intermediate_size=64,
            adaln_dim=16,
            llm_features_dim=16,
            mrope_section=(2, 1, 1),
        )
    state = tiny.state_dict()
    fused = {}
    for key, value in state.items():
        if ".attention.to_q." in key:
            parts = [state[key.replace("to_q", n)] for n in ("to_q", "to_k", "to_v")]
            fused[key.replace("to_q", "qkv")] = torch.cat(parts)
        elif ".to_k." not in key and ".to_v." not in key:
            fused[key.replace(".to_out.0.", ".o.")] = value
    stored: dict[str, Tensor] = {}
    for key, value in fused.items():
        if value.ndim == 2 and "embed_image_indicator" not in key:
            scale = value.abs().amax(dim=1) / 448
            stored[key] = (value / scale[:, None]).to(torch.float8_e4m3fn)
            stored[f"{key}_scale"] = scale
        else:
            stored[key] = value.to(torch.bfloat16)
    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        os.makedirs(f"{directory}/transformer")
        tiny.save_config(f"{directory}/transformer")
        save_file(stored, f"{directory}/transformer/model.safetensors")
        for dtype in (torch.float32, torch.bfloat16):
            loader = ModelLoader(
                pretrained_model_id=directory, subfolder="transformer", dtype=dtype
            )
            real = actor.build_model(loader, meta=False)
            meta = actor.build_model(loader, meta=True)
            layout = {k: (v.shape, v.dtype) for k, v in real.state_dict().items()}
            assert layout == {
                k: (v.shape, v.dtype) for k, v in meta.state_dict().items()
            }
            assert {v.dtype for v in real.state_dict().values()} == {dtype}
            inv_freq = real.state_dict()["rotary_emb.inv_freq"]
            assert torch.equal(
                inv_freq, tiny.get_buffer("rotary_emb.inv_freq").to(dtype)
            )
            q = real.get_parameter("layers.0.attention.to_q.weight")
            k = stored["layers.0.attention.qkv.weight"][:32].to(dtype)
            scale = stored["layers.0.attention.qkv.weight_scale"][:32].to(dtype)
            assert torch.equal(q, k * scale[:, None])
            torch.testing.assert_close(
                real.get_parameter("layers.0.attention.to_out.0.weight"),
                state["layers.0.attention.to_out.0.weight"].to(dtype),
                rtol=0.07,
                atol=1e-3,
            )
    print(
        "[green]ideogram4 defaults, fp8 key conversion and rounded RoPE table ok[/green]"
    )
