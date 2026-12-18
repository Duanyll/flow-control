"""FC2 FLUX.1 checks with local, randomly initialized diffusers weights."""

import asyncio
from pathlib import Path
from typing import Any

import torch

from flow_control.fc2.models import (
    AliasVariant,
    DiT,
    EmaVariant,
    Flux1DiT,
    Learning,
    LoRAVariant,
    ModelLoader,
    Sampling,
)
from flow_control.fc2.runtime import ActorName, Binding, Entry, Row, Runtime, switch
from flow_control.fc2.samplers import GridSampler


def write_tiny_flux(path: Path) -> None:
    """Real guidance embedding, double and single blocks, and the FLUX.1 packed layout."""
    from diffusers import FluxTransformer2DModel

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(71)
        model = FluxTransformer2DModel(
            in_channels=64,
            num_layers=1,
            num_single_layers=1,
            attention_head_dim=16,
            num_attention_heads=2,
            joint_attention_dim=16,
            pooled_projection_dim=8,
            guidance_embeds=True,
            axes_dims_rope=(4, 6, 6),
        )
        model.save_pretrained(path)


class _FluxRun(Entry):
    policy: ActorName[DiT] = Binding("policy", DiT)

    async def main(self) -> dict[str, Any]:
        actor = self.policy.get()
        rng = torch.Generator().manual_seed(3)
        rows = [
            Row(
                image_size=size,
                noisy_latents=torch.randn(1, 4, 64, generator=rng),
                prompt_embeds=torch.randn(1, 4, 16, generator=rng),
                pooled_prompt_embeds=torch.randn(1, 8, generator=rng),
                sigma=t,
            )
            for size, t in [((32, 32), 1.0), ((32, 32), 0.6), ((16, 64), 0.2)]
        ]

        # Same token count, different positional IDs. The third result needs
        # its own rotary grid even when all three requests arrive together.
        batch = await asyncio.gather(*(actor.velocity(row) for row in rows))
        for row, out in zip(rows, batch, strict=True):
            assert not out.requires_grad
            torch.testing.assert_close(out, await actor.velocity(row))

        async def update() -> None:
            # A single backward spans two slots. Without pinned recomputation
            # the second slot's gradients changed silently in the FLUX probe.
            vs = await asyncio.gather(
                *(actor.velocity(row, grad=True) for row in rows),
                actor.velocity(rows[0], variant="other", grad=True),
            )
            await actor.backward(torch.cat(vs).square().mean())
            await actor.step()

        await update()
        checkpoint = await actor.training_state()
        assert all(
            ".lora." in key or ".clones." in key or key.startswith("variant_counts.")
            for key in checkpoint["parameters"]
        )
        assert checkpoint["parameters"]["variant_counts.ema"].item() == 1
        # A zero-decay copy declared before its source must see this update.
        for key, value in checkpoint["parameters"].items():
            if ".ema_copy." in key:
                assert torch.equal(
                    value, checkpoint["parameters"][key.replace(".ema_copy.", ".ema.")]
                )
        base, ref, policy, ema = await asyncio.gather(
            *(
                actor.velocity(rows[0], variant=name)
                for name in ("base", "ref", "default", "ema")
            )
        )
        assert torch.equal(base, ref)
        assert not torch.equal(base, policy)
        assert not torch.equal(ema, policy)
        assert not torch.equal(ema, base)
        await update()
        reference = await actor.training_state()
        assert any(
            not torch.equal(value, checkpoint["parameters"][key])
            for key, value in reference["parameters"].items()
        )

        await actor.restore(checkpoint)
        await update()
        # A second use of the same snapshot must start from its original moments.
        await actor.restore(checkpoint)
        await switch("sample")
        sample = Sampling(dit=self.policy, sampler=GridSampler(steps=1), variant="ema")
        sampled = await Sampling.model_validate_json(sample.model_dump_json())(rows[0])
        assert not sampled["latents"].requires_grad
        torch.testing.assert_close(sampled["latents"], rows[0]["noisy_latents"] - ema)
        await switch("empty")
        await switch("train")
        await update()
        resumed = await actor.training_state()
        for key in ("parameters", "optimizer", "scheduler"):
            torch.testing.assert_close(resumed[key], reference[key])
        return reference["optimizer"]["state"]


def test_flux_velocity_and_update_after_sleep(tmp_path: Path) -> None:
    """A FLUX.1 actor must keep Adam moments and parameter identity across uses."""
    write_tiny_flux(tmp_path)

    def run(checkpointing: bool, dtype: torch.dtype = torch.float32) -> dict[str, Any]:
        actor = Flux1DiT(
            loader=ModelLoader(pretrained_model_id=str(tmp_path), dtype=dtype),
            variants={
                "default": LoRAVariant(rank=2, alpha=1, extra_trainable=["x_embedder"]),
                "other": LoRAVariant(rank=2, alpha=1),
                "ema_copy": EmaVariant(of="ema", decay=0),
                "ema": EmaVariant(decay=0.5),
                "ref": AliasVariant(of="base"),
            },
            learn=Learning(
                lr_decay=0.8,
                gradient_checkpointing=checkpointing,
                trainable_dtype=torch.float32,
            ),
            micro_batch_size=3,
        )
        return Runtime(
            actors={"policy": actor},
            entry=_FluxRun(),
            placements={
                "train": {"policy": "train"},
                "sample": {"policy": "sample"},
                "empty": {},
            },
            initial="train",
            device="cpu",
        ).run()

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)
    # FP32 cloned layers and their EMA receive BF16 activations from the base.
    run(True, torch.bfloat16)
