"""FLUX.2 klein 9B KV: references run once per trajectory, then only their keys and values."""

from __future__ import annotations

from typing import Any, Literal, cast

import torch
from torch import Tensor, nn

from flow_control.fc2.runtime import Row, actor_registry

from ...loader import ModelLoader
from ..flux import guidance
from .base import Flux2DiT, image_ids, text_ids


@actor_registry.register("flux2_kv")
class Flux2KVDiT(Flux2DiT):
    """Klein 9B KV, one row per forward.

    A forward with references **extracts**: the references precede the image,
    attend only to themselves and are modulated at a fixed time, so their keys
    and values in every block depend on the references, their positions and
    the weights, and on nothing else of the row. Inside a trajectory that
    forward keeps them, and every later forward of the same references is
    **cached**: `[text | image]` alone attends to the kept keys and values.
    Branches of one trajectory that share the reference tensors, such as the
    two of CFG, share them too. A forward that may keep nothing (grad on,
    `use_cache` off, no trajectory) extracts and drops them.

    A row's `img_ids` position the generated image only. References always
    take their ids from `reference_sizes`.

    Under `torch_compile` the kept keys and values reach a block inside
    `joint_attention_kwargs`, where `dynamic_dims` marks nothing: every new
    pair of image and reference token counts compiles its own graphs.
    """

    type: Literal["flux2_kv"] = "flux2_kv"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="black-forest-labs/FLUX.2-klein-9b-kv",
        subfolder="transformer",
    )

    def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
        from diffusers.models.transformers.transformer_flux2 import (
            Flux2KVAttnProcessor,
            Flux2KVParallelSelfAttnProcessor,
        )

        model = super().build_model(loader, meta)
        transformer = cast(Any, model)
        # The processors hold no state; without KV arguments they are the
        # standard ones, which is how the padding row and a row without
        # references run.
        for block in transformer.transformer_blocks:
            block.attn.set_processor(Flux2KVAttnProcessor())
        for block in transformer.single_transformer_blocks:
            block.attn.set_processor(Flux2KVParallelSelfAttnProcessor())
        return model

    def _layout(self, row: Row) -> tuple:
        return (id(row),)

    def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
        row, x = rows[0], x[:1]
        model, dtype, device = self.selected_model, x.dtype, x.device
        text = row["prompt_embeds"].to(dtype)
        references = row.get("reference_latents", ())
        sizes = row.get("reference_sizes", ())
        # The kept keys and values were computed from the references alone:
        # they are the anchors, so a branch with another prompt reuses them.
        kept = self.cache(row, *references) if references else None
        kv = kept.get("kv") if kept is not None else None
        ids = row.get("img_ids")
        if ids is None:
            ids = image_ids(row["image_size"], 0, device)
        hidden, mode, prefix = x, None, 0
        if kv is not None:
            mode = "cached"
        elif references:
            mode = "extract"
            prefix = sum(latents.shape[1] for latents in references)
            hidden = torch.cat([*(r.to(dtype) for r in references), x], dim=1)
            ids = torch.cat([*self.reference_ids(sizes, device), ids.reshape(-1, 4)])
        if ids.shape[-2] != hidden.shape[1]:
            raise ValueError(
                f"{ids.shape[-2]} image ids for {x.shape[1]} latents of image_size "
                f"{tuple(row['image_size'])} and {prefix} of reference_sizes "
                f"{tuple(sizes)}"
            )
        txt_ids = row.get("txt_ids")
        if txt_ids is None:
            txt_ids = text_ids(text.shape[1], device)
        output = model(
            hidden_states=hidden,
            timestep=sigma[:1].to(dtype),
            guidance=guidance(
                [row], x, self.guidance, cast(Any, model).config["guidance_embeds"]
            ),
            encoder_hidden_states=text,
            txt_ids=txt_ids,
            img_ids=ids,
            kv_cache=kv,
            kv_cache_mode=mode,
            num_ref_tokens=prefix,
            return_dict=False,
        )
        if kept is not None and mode == "extract":
            kept["kv"] = output[1]
        return output[0]


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    from diffusers import Flux2Transformer2DModel
    from rich import print

    from flow_control.fc2.models.dit import Trajectory
    from flow_control.fc2.models.sampling import Sampling
    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime
    from flow_control.fc2.samplers.predictions.cfg import CfgPrediction
    from flow_control.fc2.samplers.trajectories.grid import GridSampler
    from flow_control.fc2.samplers.transitions.euler import EulerTransition

    class _Check(Entry):
        policy: ActorName[Flux2KVDiT] = Binding("policy", Flux2KVDiT)
        plain: ActorName[Flux2KVDiT] = Binding("plain", Flux2KVDiT)

        async def main(self) -> None:
            # Each forward's mode and the tokens of its image stream.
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

            small, wide = (32, 32), (16, 64)
            row = Row(
                image_size=(32, 48),
                noisy_latents=latents((32, 48)),
                prompt_embeds=torch.randn(1, 5, 24, generator=rng),
                negative={"prompt_embeds": torch.randn(1, 5, 24, generator=rng)},
                reference_latents=(latents(small), latents(wide)),
                reference_sizes=(small, wide),
            )
            guided = EulerTransition(prediction=CfgPrediction(scale=2))
            sampler = GridSampler(steps=3, transition=guided)
            cached = (await Sampling(dit=self.policy, sampler=sampler)(row))["latents"]
            # One forward over [references | image] serves both CFG branches;
            # the other five see the image alone.
            assert forwards == [("extract", 14)] + [("cached", 6)] * 5, forwards
            forwards.clear()
            again = (await Sampling(dit=self.plain, sampler=sampler)(row))["latents"]
            assert forwards == [("extract", 14)] * 6, forwards
            torch.testing.assert_close(cached, again)

            # Without a trajectory nothing is kept. Inside one, other
            # references are extracted on their own, also in another order.
            actor = self.policy.get()
            point = row | {"sigma": 0.6}
            alone = await actor.velocity(point)
            # The klein weights have no guidance embedding.
            torch.testing.assert_close(
                await actor.velocity(point | {"guidance": 0}), alone
            )
            forwards.clear()
            kept = point | {"trajectory": Trajectory()}
            swapped = kept | {
                "reference_latents": row["reference_latents"][::-1],
                "reference_sizes": (wide, small),
            }
            first, replay, other, bare = [
                await actor.velocity(r)
                for r in (kept, kept, swapped, kept | {"reference_latents": ()})
            ]
            modes = [mode for mode, _ in forwards]
            assert modes == ["extract", "cached", "extract", None], modes
            torch.testing.assert_close(first, alone, rtol=0, atol=0)
            torch.testing.assert_close(replay, alone)
            assert not torch.allclose(other, alone) and not torch.allclose(bare, alone)

    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            Flux2Transformer2DModel(
                in_channels=16,
                num_layers=2,
                num_single_layers=2,
                attention_head_dim=16,
                num_attention_heads=2,
                joint_attention_dim=24,
                timestep_guidance_channels=32,
                axes_dims_rope=(4, 4, 4, 4),
                guidance_embeds=False,
            ).save_pretrained(directory)
        loader = ModelLoader(pretrained_model_id=directory, dtype="float32")
        Runtime(
            actors={
                "policy": Flux2KVDiT(loader=loader),
                "plain": Flux2KVDiT(loader=loader, use_cache=False),
            },
            entry=_Check(),
            device="cpu",
        ).run()
    print("[green]flux2 kv: one extract per reference set, replays equal ok[/green]")
