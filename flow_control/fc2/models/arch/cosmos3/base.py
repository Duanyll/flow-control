"""Cosmos3 omni transformer as a flow-matching image generator.

Cosmos3 is a Mixture-of-Transformers: every decoder layer carries two equally
sized experts, an autoregressive understanding tower for text and a diffusion
generation tower for latents. There is no separate text encoder. The prompt's
token ids enter the transformer, and at every layer the generation stream
attends to the keys and values of the understanding stream.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, Literal, cast

import torch
from diffusers.models.transformers.transformer_cosmos3 import (
    Cosmos3VLTextRotaryEmbedding,
)
from einops import rearrange
from torch import Tensor, nn

from flow_control.fc2.runtime import Row, actor_registry

from ...dit import DenseDiT
from ...latents import pack, unpack
from ...loader import ModelLoader
from .packing import Cosmos3Pack

VAE_STRIDE = 16
"""Pixels per latent cell of the Wan 2.2 autoencoder."""
PATCH = 2
"""Latent cells per token side, in the packed layout and in the transformer."""


class Cosmos3RotaryEmbedding(Cosmos3VLTextRotaryEmbedding):
    """Derive the rotary frequencies on every call instead of holding a buffer.

    Upstream registers `inv_freq` as a non-persistent buffer. The seed
    checkpoint lacks it, so after `to_empty` it is uninitialized memory and
    every rotary embedding is garbage. The table is `head_dim / 2` floats fixed
    by the config: deriving it per call costs nothing, survives meta
    construction, `to_empty` and seed loads, and leaves the state dict as it
    is. The parent's `forward` moves it to the compute device.
    """

    def __init__(
        self, head_dim: int, rope_theta: float, rope_axes_dim: Sequence[int]
    ) -> None:
        nn.Module.__init__(self)  # The parent would register the buffer.
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.rope_axes_dim = rope_axes_dim

    @property
    def inv_freq(self) -> Tensor:
        exponent = torch.arange(0, self.head_dim, 2, dtype=torch.float32)
        return 1.0 / (self.rope_theta ** (exponent / self.head_dim))


@actor_registry.register("cosmos3")
class Cosmos3DiT(DenseDiT):
    """Text to image with the Cosmos3 omni transformer, one row per forward.

    `prompt_embeds` holds the prompt's `[1, L]` int64 token ids, not
    embeddings: the understanding tower inside the transformer encodes them.
    The packed sequence has no batch dimension.
    """

    type: Literal["cosmos3"] = "cosmos3"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="nvidia/Cosmos3-Nano", subfolder="transformer"
    )
    condition_keys: ClassVar[frozenset[str]] = frozenset({"prompt_embeds"})
    # The generation expert only: the understanding tower is the text encoder.
    lora_target_modules: ClassVar[tuple[str, ...]] = (
        "self_attn.add_q_proj",
        "self_attn.add_k_proj",
        "self_attn.add_v_proj",
        "self_attn.to_add_out",
        "mlp_moe_gen.gate_proj",
        "mlp_moe_gen.up_proj",
        "mlp_moe_gen.down_proj",
    )

    def model_class(self) -> type[Any]:
        from diffusers import Cosmos3OmniTransformer

        return Cosmos3OmniTransformer

    def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
        model = super().build_model(loader, meta)
        config = cast(Any, model).config
        model.rotary_emb = Cosmos3RotaryEmbedding(
            config["head_dim"], config["rope_theta"], config["rope_axes_dim"]
        )
        return model

    def _layout(self, row: Row) -> tuple:
        return (id(row),)

    def _padding(self) -> Row:
        """One text token and one image token visit every layer."""
        cfg = cast(Any, self.selected_model).config
        return Row(
            image_size=(VAE_STRIDE * PATCH, VAE_STRIDE * PATCH),
            sigma=0.5,
            noisy_latents=torch.zeros(
                (1, 1, cfg["latent_channel"] * PATCH**2),
                device=self.device,
                dtype=self.loader.dtype,
            ),
            prompt_embeds=torch.zeros((1, 1), device=self.device, dtype=torch.long),
        )

    def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
        row = rows[0]
        config = cast(Any, self.selected_model).config
        height, width = row["image_size"]
        grid = height // VAE_STRIDE, width // VAE_STRIDE
        tokens = grid[0] // PATCH, grid[1] // PATCH
        if tokens[0] * tokens[1] != x.shape[1]:
            raise ValueError(
                f"image_size {(height, width)} expects {tokens[0] * tokens[1]} "
                f"packed latents, got {x.shape[1]}"
            )
        sequence = Cosmos3Pack.build(
            row["prompt_embeds"].to(x.device),
            tokens,
            config["unified_3d_mrope_temporal_modality_margin"],
        )
        image = rearrange(unpack(x[:1], grid, PATCH), "1 c h w -> 1 c 1 h w")
        # Sigma is in [0, 1] and the transformer multiplies by timestep_scale.
        # Its time embedder runs in fp32: near sigma 1 Cosmos3's grid steps by
        # about 7e-4, which bf16 would merge.
        timesteps = (sigma[0] / config["timestep_scale"]).expand(sequence.vision_tokens)
        (prediction,) = self._transformer(
            row,
            sequence,
            vision_tokens=[image],
            vision_token_shapes=[sequence.token_shape],
            vision_timesteps=timesteps,
            vision_noisy_frame_indexes=[sequence.noisy_frame_indexes],
        )
        velocity = pack(rearrange(prediction, "1 c 1 h w -> 1 c h w"), PATCH)
        return velocity

    def _transformer(
        self, row: Row, sequence: Cosmos3Pack, **vision: Any
    ) -> list[Tensor]:
        """The image predictions of one forward over the row's whole sequence.

        A family that replays the text stream's keys and values overrides
        this and passes `sequence.transformer_kwargs(cached=True)` when it does.
        """
        predictions, _, _ = self.selected_model(
            **sequence.transformer_kwargs(), **vision, return_dict=False
        )
        return predictions


if __name__ == "__main__":
    import asyncio
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from diffusers import Cosmos3OmniTransformer
    from rich import print

    from flow_control.fc2.models import dit as package
    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime, Telemetry

    class _Check(Entry):
        policy: ActorName[package.DiT] = Binding("policy", package.DiT)

        async def main(self) -> None:
            actor = self.policy.get()
            rng = torch.Generator().manual_seed(1)

            def row(size: tuple[int, int], length: int, sigma: float) -> Row:
                tokens = (size[0] // 32) * (size[1] // 32)
                return Row(
                    image_size=size,
                    sigma=sigma,
                    noisy_latents=torch.randn(1, tokens, 16, generator=rng),
                    prompt_embeds=torch.randint(0, 64, (1, length), generator=rng),
                )

            rows = [row((64, 96), 5, 0.9), row((96, 64), 9, 0.4), row((64, 64), 5, 0.9)]
            alone = [await actor.velocity(r) for r in rows]
            together = await asyncio.gather(*map(actor.velocity, rows))
            for a, b, r in zip(alone, together, rows, strict=True):
                assert a.shape == r["noisy_latents"].shape and a.dtype == torch.float32
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            # The same row twice shares one forward and one result.
            twice = await asyncio.gather(*(actor.velocity(rows[0]) for _ in range(2)))
            assert all(torch.equal(v, alone[0]) for v in twice)
            # Text, position and time all reach the output.
            other = rows[0] | {"prompt_embeds": rows[0]["prompt_embeds"] + 1}
            assert not torch.allclose(await actor.velocity(other), alone[0])
            later = rows[0] | {"sigma": 0.9 - 7e-4}
            assert not torch.equal(await actor.velocity(later), alone[0])

    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            Cosmos3OmniTransformer(
                head_dim=16,
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=2,
                num_key_value_heads=1,
                num_hidden_layers=2,
                latent_channel=4,
                patch_latent_dim=16,
                vocab_size=64,
                rope_axes_dim=[4, 2, 2],
            ).save_pretrained(directory)
        actor = Cosmos3DiT(
            loader=ModelLoader(pretrained_model_id=directory, dtype="float32"),
            micro_batch_size=3,
            variants={"default": {"type": "lora", "rank": 2}},
        )
        # The meta skeleton has the real state layout and no rotary buffer.
        real = actor.build_model(actor.loader, meta=False)
        meta = actor.build_model(actor.loader, meta=True)
        layout = {k: (v.shape, v.dtype) for k, v in real.state_dict().items()}
        assert layout == {k: (v.shape, v.dtype) for k, v in meta.state_dict().items()}
        assert not any("rotary" in k for k in layout)
        actor.install_variants(real, meta=False)
        targets = {
            k.split(".lora.")[0] for k, _ in real.named_parameters() if ".lora." in k
        }
        assert len(targets) == 2 * 7 and all(
            ".mlp_moe_gen." in k or ".add_" in k or "to_add_out" in k for k in targets
        )
        Runtime(
            actors={"policy": actor},
            entry=_Check(),
            device="cpu",
            batch_wait_seconds=0.05,
            telemetry=Telemetry(output_dir=Path(directory), window_seconds=3600),
        ).run()
        report = (Path(directory) / "rank0.jsonl").read_text()
        forwards = next(
            metric["histograms"]
            for line in report.splitlines()
            for metric in json.loads(line)["metrics"]
            if metric["kind"] == "forward"
        )
        assert forwards["group_rows"]["buckets"] == {"1": 8, "2": 1}
        assert forwards["rows"]["buckets"] == {"1": 9}
    print(
        "[green]cosmos3: skeleton layout, gen-expert LoRA, one row per forward[/green]"
    )
