"""Qwen-Image 2.1: one block-causal sequence of text, references and the image,
with the text and reference keys and values kept between steps."""

from __future__ import annotations

import math
from typing import Any, ClassVar, Literal, cast

import torch
from torch import Tensor, nn

from flow_control.fc2.runtime import Row, actor_registry

from ..dit import DenseDiT
from ..loader import ModelLoader

STRIDE = 16
"""Pixels per token side: the VAE's factor 16, latents unpatched."""
SLOT = 4
"""Latent tokens per image slot of the encoder: a 2 x 2 group."""


class QwenImage21Timesteps(nn.Module):
    """diffusers' `QwenImage21TemporalTimesteps` without its frequency buffer.

    The buffer is not in the state dict: a skeleton filled from a seed would
    keep it uninitialized, in the loader's dtype. The frequencies are computed
    in fp32 at each call instead, a few hundred numbers.
    """

    def __init__(self, timestep_dim: int, time_factor: float) -> None:
        super().__init__()
        self.timestep_dim = timestep_dim
        self.time_factor = time_factor

    def forward(self, timestep: Tensor) -> Tensor:
        half = self.timestep_dim // 2
        freqs = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=timestep.device, dtype=torch.float32)
            / half
        )
        args = self.time_factor * timestep.float()[:, None] * freqs[None]
        embedding = torch.cat([args.cos(), args.sin()], dim=-1)
        if self.timestep_dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding


@actor_registry.register("qwen21")
class QwenImage21DiT(DenseDiT):
    """Qwen-Image 2.1, one row per forward.

    The encoder's sequence holds the text and, at the positions its
    `image_pad_mask` marks, one slot per 2 x 2 group of each reference's
    latent tokens; the image's slots follow. Attention is causal across the
    sequence and bidirectional within each image. With the release's
    `causal_condition` the text and the references are modulated at `t = 0`,
    so their keys and values depend on the row's conditions and the weights
    alone. A forward inside a trajectory **extracts** them, and every later
    forward of the same conditions is **cached**: only the image's tokens are
    recomputed against the kept keys and values. The anchors are
    `prompt_embeds`, `image_pad_mask`, `prompt_embeds_mask` and the reference
    latents, so each CFG branch keeps its own. A forward that may keep nothing
    (grad on, `use_cache` off, no trajectory, or a model without
    `causal_condition`) runs the whole sequence and keeps nothing.

    `prompt_embeds_mask` may be None (nothing padded, as the encoder returns).
    """

    type: Literal["qwen21"] = "qwen21"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="Qwen/Qwen-Image-2.1", subfolder="transformer"
    )
    condition_keys: ClassVar[frozenset[str]] = frozenset(
        {
            "prompt_embeds",
            "prompt_embeds_mask",
            "image_pad_mask",
            "reference_latents",
            "reference_sizes",
        }
    )
    lora_target_modules: ClassVar[tuple[str, ...]] = (
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out.0",
    )

    def model_class(self) -> type[Any]:
        from diffusers import QwenImage21Transformer2DModel

        return QwenImage21Transformer2DModel

    def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
        from diffusers.models.transformers.transformer_qwenimage21 import (
            QwenImage21Rope,
        )

        model = super().build_model(loader, meta)
        transformer = cast(Any, model)
        # The rotary tables are complex64 tensors in a plain list: to_empty and
        # a dtype cast leave them alone, and as buffers a bf16 cast would drop
        # their phase. Build them on the host, also for a meta skeleton.
        rope = transformer.pos_embed
        with torch.device("cpu"):
            transformer.pos_embed = QwenImage21Rope(rope.theta, rope.axes_dim)
        time_proj = transformer.time_text_embed.time_proj
        transformer.time_text_embed.time_proj = QwenImage21Timesteps(
            time_proj.timestep_dim, time_proj.time_factor
        )
        return model

    def _layout(self, row: Row) -> tuple:
        return (id(row),)

    def _padding(self) -> Row:
        """A 32 x 32 image (one slot) and one text token visit every block."""
        cfg = cast(Any, self.selected_model).config

        def zeros(tokens: int, width: int) -> Tensor:
            return torch.zeros(
                (1, tokens, width), device=self.device, dtype=self.loader.dtype
            )

        return Row(
            image_size=(2 * STRIDE, 2 * STRIDE),
            sigma=0.5,
            noisy_latents=zeros(SLOT, cfg["in_channels"]),
            prompt_embeds=zeros(1, cfg["context_in_dim"]),
            image_pad_mask=torch.zeros((1, 1), device=self.device, dtype=torch.bool),
        )

    def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
        from diffusers.models.transformers.transformer_qwenimage21 import (
            QwenImage21KVCache,
        )

        row, x = rows[0], x[:1]
        model, dtype, tokens = cast(Any, self.selected_model), x.dtype, x.shape[1]
        references = row.get("reference_latents", ())
        sizes = (*row.get("reference_sizes", ()), row["image_size"])
        text, slots = row["prompt_embeds"], row["image_pad_mask"]
        padding = row.get("prompt_embeds_mask")
        kept = None
        if model.config["causal_condition"]:
            # Exactly what the kept keys and values are computed from.
            masks = (slots,) if padding is None else (slots, padding)
            kept = self.cache(row, text, *masks, *references)
        kv, mode = None, None
        if kept is not None:
            kv = kept.get("kv")
            mode = "cached" if kv is not None else "extract"
            if kv is None:
                kv = QwenImage21KVCache(len(model.transformer_blocks))
        output = model(
            hidden_states=torch.cat([*(r.to(dtype) for r in references), x], dim=1),
            encoder_hidden_states=text.to(dtype),
            encoder_hidden_states_mask=padding,
            timestep=sigma[:1].to(dtype),
            img_shapes=[[(1, h // STRIDE, w // STRIDE) for h, w in sizes]],
            img_mask=torch.cat(
                [slots, slots.new_ones(1, tokens // SLOT, dtype=torch.bool)], dim=1
            ),
            kv_cache=kv,
            kv_cache_mode=mode,
            return_dict=False,
        )[0]
        if kept is not None and mode == "extract":
            kept["kv"] = kv
        # Rows share a forward only when they are one and the same row.
        return output[:, -tokens:].expand(len(rows), -1, -1)


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    from diffusers import QwenImage21Transformer2DModel
    from diffusers.models.transformers.transformer_qwenimage21 import (
        QwenImage21Rope,
        QwenImage21TemporalTimesteps,
    )
    from rich import print

    from flow_control.fc2.models.dit import Trajectory
    from flow_control.fc2.models.learning import Learning
    from flow_control.fc2.models.sampling import Sampling
    from flow_control.fc2.models.slots import LoRAVariant
    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime
    from flow_control.fc2.samplers.predictions.cfg import CfgPrediction
    from flow_control.fc2.samplers.trajectories.grid import GridSampler
    from flow_control.fc2.samplers.transitions.euler import EulerTransition

    # The patched modules compute what diffusers' do, in fp32.
    t = torch.tensor([0.3, 0.0, 0.97])
    torch.testing.assert_close(
        QwenImage21Timesteps(256, 1000.0)(t), QwenImage21TemporalTimesteps(256)(t)
    )

    class _Check(Entry):
        policy: ActorName[QwenImage21DiT] = Binding("policy", QwenImage21DiT)
        plain: ActorName[QwenImage21DiT] = Binding("plain", QwenImage21DiT)

        async def main(self) -> None:
            # Each forward's mode and the tokens of its joint sequence.
            forwards: list[tuple[str | None, int]] = []
            for binding in (self.policy, self.plain):
                binding.get().model.register_forward_pre_hook(
                    lambda module, args, kwargs: forwards.append(
                        (kwargs["kv_cache_mode"], kwargs["hidden_states"].shape[1])
                    ),
                    with_kwargs=True,
                )
            rng = torch.Generator().manual_seed(0)

            def latents(size: tuple[int, int]) -> Tensor:
                return torch.randn(1, size[0] * size[1] // 256, 16, generator=rng)

            def text(*parts: int | tuple[int, int]) -> dict[str, Tensor]:
                """Text runs (ints) and the slots of references (sizes)."""
                mask = [
                    torch.full((p,), False)
                    if isinstance(p, int)
                    else torch.full((p[0] * p[1] // 1024,), True)
                    for p in parts
                ]
                slots = torch.cat(mask)[None]
                embeds = torch.randn(1, slots.shape[1], 24, generator=rng)
                return {"prompt_embeds": embeds, "image_pad_mask": slots}

            small, wide = (32, 32), (32, 64)
            row = Row(
                image_size=(64, 32),
                noisy_latents=latents((64, 32)),
                reference_latents=(latents(small), latents(wide)),
                reference_sizes=(small, wide),
                negative=text(3, small, 1, wide, 2),
                **text(4, small, 2, wide, 3),
            )
            guided = EulerTransition(prediction=CfgPrediction(scale=2))
            sampler = GridSampler(steps=3, transition=guided)
            cached = (await Sampling(dit=self.policy, sampler=sampler)(row))["latents"]
            # Each CFG branch extracts once; the other forwards replay.
            assert [mode for mode, _ in forwards] == ["extract"] * 2 + ["cached"] * 4
            forwards.clear()
            again = (await Sampling(dit=self.plain, sampler=sampler)(row))["latents"]
            # Every forward reads the references and the image: 4 + 8 + 8 tokens.
            assert forwards == [(None, 20)] * 6, forwards
            torch.testing.assert_close(cached, again)

            # A grad forward on a row of a trajectory neither reads nor fills it.
            actor = self.policy.get()
            point = row | {"sigma": 0.6, "trajectory": Trajectory()}
            forwards.clear()
            alone = await actor.velocity(point.without("trajectory"))
            first, graded, replay = [
                await actor.velocity(point, grad=grad) for grad in (False, True, False)
            ]
            torch.testing.assert_close(first, alone, rtol=0, atol=0)
            torch.testing.assert_close(graded.detach(), alone)
            torch.testing.assert_close(replay, alone)
            # A step makes the kept keys and values stale: extract again.
            await actor.backward(graded.square().mean())
            await actor.step()
            moved = await actor.velocity(point)
            assert not torch.allclose(moved, alone)
            modes = [mode for mode, _ in forwards]
            assert modes == [None, "extract", None, "cached", "extract"], modes

    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            QwenImage21Transformer2DModel(
                in_channels=16,
                out_channels=16,
                num_layers=2,
                attention_head_dim=16,
                num_attention_heads=2,
                context_in_dim=24,
                axes_dims_rope=(4, 6, 6),
            ).save_pretrained(directory)
        dit = QwenImage21DiT(
            loader=ModelLoader(pretrained_model_id=directory, dtype="float32")
        )
        # The skeleton has the real state layout and takes it after to_empty;
        # its rotary tables are real ones.
        real = cast(Any, dit.build_model(dit.loader, meta=False))
        meta = cast(Any, dit.build_model(dit.loader, meta=True))
        layout = {k: (v.shape, v.dtype) for k, v in real.state_dict().items()}
        assert {k: (v.shape, v.dtype) for k, v in meta.state_dict().items()} == layout
        meta.to_empty(device="cpu").load_state_dict(real.state_dict(), strict=True)
        original = QwenImage21Rope(10000, [4, 6, 6]).freqs
        for tables in (real.pos_embed.freqs, meta.pos_embed.freqs):
            assert all(map(torch.equal, tables, original))
        lora = {"default": LoRAVariant(rank=2, init="gaussian")}
        Runtime(
            actors={
                "policy": QwenImage21DiT(
                    loader=dit.loader, variants=lora, learn=Learning()
                ),
                "plain": QwenImage21DiT(
                    loader=dit.loader, variants=lora, use_cache=False
                ),
            },
            entry=_Check(),
            device="cpu",
        ).run()
    print(
        "[green]qwen21: skeleton, one extract per CFG branch, replays equal ok[/green]"
    )
