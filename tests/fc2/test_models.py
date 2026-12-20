"""FC2 model checks with local, randomly initialized diffusers weights."""

import asyncio
from pathlib import Path
from typing import Any

import pytest
import torch

from flow_control.fc2.models import (
    AliasVariant,
    DiT,
    EmaVariant,
    FullVariant,
    Learning,
    LoRAVariant,
    ModelLoader,
    Sampling,
)
from flow_control.fc2.models.arch.flux1.base import Flux1DiT
from flow_control.fc2.models.arch.ideogram4 import Ideogram4DiT
from flow_control.fc2.models.blocks.checkpoint import CheckpointingPolicy
from flow_control.fc2.models.optim.schedules import ExponentialSchedule
from flow_control.fc2.runtime import ActorName, Binding, Entry, Row, Runtime, switch
from flow_control.fc2.samplers.predictions.cfg import CfgPrediction
from flow_control.fc2.samplers.predictions.model import ModelPrediction
from flow_control.fc2.samplers.trajectories.grid import GridSampler
from flow_control.fc2.samplers.transitions.euler import EulerTransition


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
        with pytest.raises(RuntimeError, match="cannot train"):
            await actor.velocity(rows[0], grad=True)
        with pytest.raises(RuntimeError, match="cannot train"):
            await actor.padding_loss()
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


class _AsymmetricRun(Entry):
    policy: ActorName[DiT] = Binding("policy", DiT)

    async def main(self) -> None:
        actor = self.policy.get()
        row = Row(
            image_size=(32, 32),
            noisy_latents=torch.ones(1, 4, 64),
            prompt_embeds=torch.ones(1, 3, 16),
            sigma=1.0,
        )
        # First call the independently loaded branch through an alias to its
        # clone's EMA. The source determines the image-only input convention.
        assert actor.origin("ref") == "uncond"
        image = row.without("prompt_embeds")
        neg = await actor.velocity(image, variant="ref")
        pos = await actor.velocity(row)
        assert not torch.equal(pos, neg)
        cfg = CfgPrediction(
            scale=3,
            negative=ModelPrediction(variant="ref"),
            negative_condition="positive",
        )
        sample = Sampling(
            dit=self.policy,
            sampler=GridSampler(steps=1, transition=EulerTransition(prediction=cfg)),
        )
        output = await Sampling.model_validate_json(sample.model_dump_json())(row)
        torch.testing.assert_close(
            output["latents"], row["noisy_latents"] - (neg + 3 * (pos - neg))
        )

        initial = await actor.training_state()
        clone = await actor.velocity(image, variant="clone", grad=True)
        await actor.backward(clone.square().mean())
        await actor.step()
        moved = await actor.velocity(image, variant="ref")
        assert not torch.equal(neg, moved)
        torch.testing.assert_close(moved, await actor.velocity(image, variant="clone"))
        torch.testing.assert_close(neg, await actor.velocity(image, variant="uncond"))
        await actor.restore(initial)
        torch.testing.assert_close(neg, await actor.velocity(image, variant="ref"))
        torch.testing.assert_close(neg, await actor.velocity(image, variant="clone"))


def test_flux_velocity_and_update_after_sleep(tmp_path: Path) -> None:
    """A FLUX.1 actor must keep Adam moments and parameter identity across uses."""
    write_tiny_flux(tmp_path)

    def run(
        checkpointing: CheckpointingPolicy,
        dtype: torch.dtype = torch.float32,
        storage: torch.dtype | None = None,
    ) -> dict[str, Any]:
        actor = Flux1DiT(
            loader=ModelLoader(pretrained_model_id=str(tmp_path), dtype=dtype),
            storage_dtype=storage,
            variants={
                "default": LoRAVariant(rank=2, alpha=1, extra_trainable=["x_embedder"]),
                "other": LoRAVariant(rank=2, alpha=1),
                "ema_copy": EmaVariant(of="ema", decay=0),
                "ema": EmaVariant(decay=0.5),
                "ref": AliasVariant(of="base"),
            },
            learn=Learning(
                schedule=ExponentialSchedule(gamma=0.8),
                trainable_dtype=torch.float32,
            ),
            gradient_checkpointing=checkpointing,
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

    plain = run("none")
    torch.testing.assert_close(run("block"), plain, rtol=0, atol=0)
    # Kept attention outputs stand in for the recomputed ones bit for bit.
    torch.testing.assert_close(run("selective"), plain, rtol=0, atol=0)
    # FP32 cloned layers and their EMA receive BF16 activations from the base.
    run("block", torch.bfloat16)
    # Layerwise upcasting puts a frozen weight back into fp8 before backward
    # reads what the fused LoRA projection saved. Its hooks stay in place
    # across the placement changes of the run.
    run("selective", torch.bfloat16, torch.float8_e4m3fn)

    from diffusers import Ideogram4Transformer2DModel

    def write_branch(name: str) -> ModelLoader:
        path = tmp_path / name
        Ideogram4Transformer2DModel(
            in_channels=64,
            num_layers=1,
            attention_head_dim=16,
            num_attention_heads=2,
            intermediate_size=64,
            adaln_dim=16,
            llm_features_dim=16,
            mrope_section=(2, 1, 1),
        ).save_pretrained(path)
        return ModelLoader(pretrained_model_id=str(path), dtype=torch.float32)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        policy = Ideogram4DiT(
            loader=write_branch("cond"),
            variants={
                "uncond": FullVariant(loader=write_branch("image")),
                "clone": FullVariant(of="uncond", trainable=True),
                "ref": AliasVariant(of="ema"),
                "ema": EmaVariant(of="clone", decay=0),
            },
            learn=Learning(),
        )
    Runtime(actors={"policy": policy}, entry=_AsymmetricRun(), device="cpu").run()
