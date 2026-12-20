"""HiDream-O1 as a flow-matching image generator: pixels in, x0 out, one row per forward."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal, cast

import torch
from pydantic import model_validator
from torch import Tensor, nn

from flow_control.fc2.runtime import Row, actor_registry

from ...dit import DenseDiT
from ...loader import ModelLoader

HIDREAM_O1_FULL = "HiDream-ai/HiDream-O1-Image"
HIDREAM_O1_DEV = "HiDream-ai/HiDream-O1-Image-Dev"
PATCH = 32
"""Pixels per token side. Pixels are the latents, so this is the packing too."""


def sequence(
    config: Any,
    input_ids: Tensor,
    grids: Sequence[tuple[int, int]],
    thumbnails: Tensor | None,
    timestep_tokens: int,
) -> tuple[Tensor, Tensor]:
    """Host `position_ids` `[3, 1, S]` and `token_types` `[1, S]` of the
    sequence `[text | target | references]`, `grids` in that image order.

    As the official `build_t2i_text_sample` and edit branch build it: an image
    of `n` tokens is the segment `[vision_start, image_token * (n - 1)]`. The
    mRoPE index takes the thumbnails' grids, in merged tokens, before the
    images', and places the images from a fixed point. Token type 1 marks the
    trailing timestep tokens of the text and every image token: they attend to
    the whole sequence, the rest causally.
    """
    from flow_control.third_party.hidream_o1 import get_rope_index_fix_point

    ids = input_ids.cpu()
    segments = []
    for h, w in grids:
        segment = torch.full((1, h * w), config.image_token_id, dtype=ids.dtype)
        segment[0, 0] = config.vision_start_token_id
        segments.append(segment)
    padded = torch.cat([ids, *segments], dim=-1)
    images = torch.tensor([[1, h, w] for h, w in grids])
    skip = [1] * len(grids)
    if thumbnails is not None:
        merged = thumbnails.cpu().clone()
        merged[:, 1:] //= config.vision_config.spatial_merge_size
        images = torch.cat([merged, images])
        skip = [0] * len(merged) + skip
    positions, _ = get_rope_index_fix_point(
        1,  # the grids above are in tokens already
        config.image_token_id,
        config.video_token_id,
        config.vision_start_token_id,
        input_ids=cast(torch.LongTensor, padded),
        image_grid_thw=cast(torch.LongTensor, images),
        video_grid_thw=None,
        attention_mask=None,
        skip_vision_start_token=skip,
    )
    types = torch.zeros_like(padded)
    types[0, ids.shape[1] - timestep_tokens :] = 1
    return positions, types


@actor_registry.register("hidream_full")
class HiDreamO1DiT(DenseDiT):
    """HiDream-O1-Image, the undistilled release: true CFG against `" "`.

    There is no VAE and no text encoder. `input_ids` are the prompt's token ids
    (with the thumbnails' placeholders and `pixel_values` on the edit path),
    read by the same transformer that denoises. Latents are pixels scaled by
    `latent_scaling` (the preset's identity VAE), packed 32 x 32 into 3072
    channels, which is the model's `vinputs` layout; references follow the
    target on the token axis. The model's time runs from 0 (noise) to 1 and is
    embedded in fp32; it predicts x0, turned into a velocity with sigma
    clamped at `sigma_eps` (official `T_EPS`). Attention is the dense 4D-mask
    path: the flash path needs the flash_attn package, which is not installed.
    """

    type: Literal["hidream_full"] = "hidream_full"
    loader: ModelLoader = ModelLoader(pretrained_model_id=HIDREAM_O1_FULL)
    latent_scaling: float = 0.125
    """Pixel to latent scale; equals the preset's `IdentityVAE.scaling`."""
    sigma_eps: float = 1e-3
    """Sigma clamp of the x0 to velocity conversion (official `T_EPS`)."""
    num_timestep_tokens: int = 1
    """Trailing `<|tms_token|>`s of `input_ids`; equals the encoder's."""

    runtime_fields: ClassVar[frozenset[str]] = DenseDiT.runtime_fields | {
        "latent_scaling",
        "sigma_eps",
        "num_timestep_tokens",
    }
    condition_keys: ClassVar[frozenset[str]] = frozenset(
        {
            "input_ids",
            "pixel_values",
            "image_grid_thw",
            "reference_latents",
            "reference_sizes",
        }
    )
    # The language model's attention. The vision tower names its projections
    # qkv and proj, so the SigLIP path stays frozen.
    lora_target_modules: ClassVar[tuple[str, ...]] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    )

    @model_validator(mode="before")
    @classmethod
    def _no_flash_path(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and "use_flash_attn" in data:
            raise ValueError(
                "use_flash_attn is not supported: the flash path needs the flash_attn "
                "package, which is not installed and may not be added. HiDream-O1 "
                "runs the dense 4D-mask attention path, which computes the same "
                "attention; remove the field."
            )
        return data

    def model_class(self) -> type[Any]:
        from .modeling import HiDreamO1Transformer

        return HiDreamO1Transformer

    def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
        model = super().build_model(loader, meta)
        if meta:
            # The skeleton cast its rotary tables to the loader's dtype; the
            # seed carries them in fp32.
            cast(Any, model).restore_rope_tables()
        return model

    def _layout(self, row: Row) -> tuple:
        return (id(row),)

    def _padding(self) -> Row:
        """One text token and two image tokens, the fewest an image segment
        holds; the vision tower runs on its dummy."""
        return Row(
            image_size=(PATCH, 2 * PATCH),
            sigma=0.5,
            noisy_latents=torch.zeros(
                (1, 2, 3 * PATCH**2), device=self.device, dtype=self.loader.dtype
            ),
            input_ids=torch.zeros((1, 1), device=self.device, dtype=torch.long),
        )

    def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
        row, model, device = rows[0], cast(Any, self.selected_model), x.device
        height, width = row["image_size"]
        grid = height // PATCH, width // PATCH
        if grid[0] * grid[1] != x.shape[1]:
            raise ValueError(
                f"image_size {(height, width)} expects {grid[0] * grid[1]} packed "
                f"latents, got {x.shape[1]}"
            )
        ids = row["input_ids"]
        thumbnails = row.get("image_grid_thw")
        grids = [grid] + [
            (h // PATCH, w // PATCH) for h, w in row.get("reference_sizes", ())
        ]
        positions, types = sequence(
            model.config, ids, grids, thumbnails, self.num_timestep_tokens
        )
        latents = [x[:1]] + [
            latent.to(device, x.dtype) for latent in row.get("reference_latents", ())
        ]
        pixels = row.get("pixel_values")
        output = model(
            input_ids=ids.to(device),
            position_ids=positions.to(device),
            vinputs=torch.cat(latents, dim=1) / self.latent_scaling,
            timestep=1 - sigma[:1],
            token_types=types.to(device),
            pixel_values=None if pixels is None else pixels.to(device, x.dtype),
            image_grid_thw=None if thumbnails is None else thumbnails.to(device),
            visit_vision=(
                self.shard_group is not None
                and pixels is None
                and not torch.is_grad_enabled()
            ),
        )
        # The target's tokens follow the text.
        start = ids.shape[1]
        x0 = output.x_pred[:, start : start + x.shape[1]].float() * self.latent_scaling
        clamped = sigma[:1].clamp_min(self.sigma_eps)[:, None, None]
        velocity = (x[:1].float() - x0) / clamped
        # Rows share a forward only when they are one and the same row.
        return velocity.expand(len(rows), -1, -1)


@actor_registry.register("hidream_dev")
class HiDreamO1DevDiT(HiDreamO1DiT):
    """HiDream-O1-Image-Dev, the 28-step distilled release: guidance-free, with
    the flash re-noise sampler. The forward is the same."""

    type: Literal["hidream_dev"] = "hidream_dev"
    loader: ModelLoader = ModelLoader(pretrained_model_id=HIDREAM_O1_DEV)


if __name__ == "__main__":
    import asyncio
    import os
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from rich import print
    from safetensors.torch import save_file
    from transformers import AutoConfig

    from flow_control.fc2.models import dit as package
    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    from .modeling import HiDreamO1Transformer

    # The release's configuration shrunk to a CPU toy that keeps every module
    # kind and the vocabulary (for the special token ids).
    config: Any = AutoConfig.from_pretrained(HIDREAM_O1_FULL)
    config.text_config.update(
        {
            "num_hidden_layers": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
        }
    )
    config.vision_config.update(
        {
            "depth": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 2,
            "out_hidden_size": 64,
            "deepstack_visual_indexes": [0],
        }
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        tiny = HiDreamO1Transformer(config)
        # Random init zeroes the output layer.
        nn.init.normal_(
            tiny.get_parameter("model.final_layer2.linear.weight"), std=0.05
        )
    tables = {k: v for k, v in tiny.state_dict().items() if "inv_freq" in k}

    class _Check(Entry):
        policy: ActorName[package.DiT] = Binding("policy", package.DiT)

        async def main(self) -> None:
            actor = self.policy.get()
            rng = torch.Generator().manual_seed(1)

            def row(
                size: tuple[int, int], text: list[int], sigma: float, **more: Any
            ) -> Row:
                tokens = (size[0] // PATCH) * (size[1] // PATCH)
                return Row(
                    image_size=size,
                    sigma=sigma,
                    noisy_latents=torch.randn(1, tokens, 3 * PATCH**2, generator=rng),
                    input_ids=torch.tensor([text]),
                    **more,
                )

            tms = 151673
            start, pad, end = (
                config.vision_start_token_id,
                config.image_token_id,
                config.vision_end_token_id,
            )
            # An edit row: one 2 x 2-patch thumbnail (one merged token) and a
            # 32 x 64 reference after the target.
            edit = row(
                (64, 32),
                [5, start, pad, end, 9, tms],
                0.6,
                pixel_values=torch.randn(4, 3 * 2 * 16 * 16, generator=rng),
                image_grid_thw=torch.tensor([[1, 2, 2]]),
                reference_latents=(torch.randn(1, 2, 3 * PATCH**2, generator=rng),),
                reference_sizes=((32, 64),),
            )
            rows = [row((64, 96), [3, 7, tms], 1.0), row((96, 64), [4, tms], 0.4), edit]
            alone = [await actor.velocity(r) for r in rows]
            together = await asyncio.gather(*map(actor.velocity, rows))
            for a, b, r in zip(alone, together, rows, strict=True):
                assert a.shape == r["noisy_latents"].shape and a.dtype == torch.float32
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            # The time embedding sees fp32: sigma 1 and 1 - 1e-3 stay apart.
            later = await actor.velocity(rows[0] | {"sigma": 1.0 - 1e-3})
            assert not torch.equal(later, alone[0])
            # The thumbnail, the reference and the text all reach the target.
            for change in (
                {"pixel_values": edit["pixel_values"] + 1},
                {"reference_latents": (edit["reference_latents"][0] + 1,)},
                {"input_ids": edit["input_ids"] + (edit["input_ids"] == 5)},
            ):
                assert not torch.allclose(await actor.velocity(edit | change), alone[2])

    try:
        HiDreamO1DiT.model_validate({"use_flash_attn": False})
    except ValueError as error:
        assert "flash_attn package" in str(error)
    else:
        raise AssertionError("use_flash_attn must be rejected")
    assert HiDreamO1DevDiT().loader.pretrained_model_id == HIDREAM_O1_DEV
    signed = HiDreamO1DiT(sigma_eps=0.01, num_timestep_tokens=2).seed_config()
    assert signed == HiDreamO1DiT().seed_config()

    with TemporaryDirectory(dir=os.environ.get("TMPDIR"), ignore_cleanup_errors=True) as directory:  # fmt: skip
        # Saved like the release: without the rotary tables.
        config.save_pretrained(directory)
        state = {k: v for k, v in tiny.state_dict().items() if k not in tables}
        save_file(state, Path(directory) / "model.safetensors")
        actor = HiDreamO1DiT.model_validate(
            {
                "loader": {"pretrained_model_id": directory},
                "variants": {"default": {"type": "lora", "rank": 2}},
            }
        )
        # The skeleton has the real state layout; the rotary tables stay fp32
        # and come back exact after a load.
        real = actor.build_model(actor.loader, meta=False)
        meta = actor.build_model(actor.loader, meta=True)
        layout = {k: (v.shape, v.dtype) for k, v in real.state_dict().items()}
        assert layout == {k: (v.shape, v.dtype) for k, v in meta.state_dict().items()}
        assert all(torch.equal(real.state_dict()[k], v) for k, v in tables.items())
        assert {layout[k][1] for k in tables} == {torch.float32} and len(tables) == 3
        actor.install_variants(real, meta=False)
        targets = {k.split(".lora.")[0].rsplit(".", 1)[-1] for k, _ in real.named_parameters() if ".lora." in k}  # fmt: skip
        assert targets == set(HiDreamO1DiT.lora_target_modules), targets
        Runtime(
            actors={
                "policy": HiDreamO1DiT(
                    loader=ModelLoader(pretrained_model_id=directory, dtype="float32"),
                    micro_batch_size=3,
                )
            },
            entry=_Check(),
            device="cpu",
            batch_wait_seconds=0.5,
        ).run()
    print(
        "[green]hidream: skeleton and rotary tables, sequences, one row per forward[/green]"
    )
