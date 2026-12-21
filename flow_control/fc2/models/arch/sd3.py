"""Stable Diffusion 3 and 3.5: an MMDiT that patchifies `BCHW` latents itself."""

from __future__ import annotations

from typing import Any, ClassVar, Literal, cast

import torch
from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry

from ..dit import DenseDiT, collate
from ..latents import pack, unpack
from ..loader import ModelLoader
from ..slots import Targets


@actor_registry.register("sd3")
class SD3DiT(DenseDiT):
    """The model reads the latents as `[B, C, H / 8, W / 8]` and returns the
    velocity in that layout; the packed tokens are unpacked before the
    forward and the output packed again. Time runs in `[0, 1000]`. No
    guidance embedding: CFG is the sampler's, with a negative row."""

    type: Literal["sd3"] = "sd3"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="stabilityai/stable-diffusion-3.5-medium",
        subfolder="transformer",
    )
    condition_keys: ClassVar[frozenset[str]] = frozenset(
        {"prompt_embeds", "pooled_prompt_embeds"}
    )
    lora_target_modules: ClassVar[Targets] = (
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out.0",
        "attn.add_q_proj",
        "attn.add_k_proj",
        "attn.add_v_proj",
        "attn.to_add_out",
    )

    def model_class(self) -> type[Any]:
        from diffusers import SD3Transformer2DModel

        return SD3Transformer2DModel

    def _layout(self, row: Row) -> tuple:
        return tuple(row["image_size"]), row["prompt_embeds"].shape[1]

    def _padding(self) -> Row:
        """One image token and one text token visit every block."""
        cfg = cast(Any, self.selected_model).config

        def zeros(*shape: int) -> Tensor:
            return torch.zeros(shape, device=self.device, dtype=self.loader.dtype)

        return Row(
            image_size=(16, 16),
            sigma=0.5,
            noisy_latents=zeros(1, 1, cfg["in_channels"] * 4),
            prompt_embeds=zeros(1, 1, cfg["joint_attention_dim"]),
            pooled_prompt_embeds=zeros(1, cfg["pooled_projection_dim"]),
        )

    def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
        # Packed tokens hold 2 x 2 patches of the VAE's stride-8 latents.
        height, width = rows[0]["image_size"]
        output = self.selected_model(
            hidden_states=unpack(x, (height // 8, width // 8), 2),
            timestep=sigma.to(x.dtype) * 1000,
            encoder_hidden_states=collate(rows, "prompt_embeds", x.dtype),
            pooled_projections=collate(rows, "pooled_prompt_embeds", x.dtype),
            return_dict=False,
        )[0]
        return pack(output, 2)


if __name__ == "__main__":
    import asyncio
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from diffusers import SD3Transformer2DModel
    from rich import print

    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime, Telemetry

    class _Check(Entry):
        policy: ActorName[SD3DiT] = Binding("policy", SD3DiT)

        async def main(self) -> tuple[Row, Tensor]:
            actor = self.policy.get()
            batches: list[int] = []
            actor.model.register_forward_pre_hook(
                lambda module, args, kwargs: batches.append(
                    len(kwargs["hidden_states"])
                ),
                with_kwargs=True,
            )
            rng = torch.Generator().manual_seed(0)

            def row(size: tuple[int, int], text: int, sigma: float) -> Row:
                tokens = size[0] * size[1] // 256
                return Row(
                    image_size=size,
                    sigma=sigma,
                    noisy_latents=torch.randn(1, tokens, 16, generator=rng),
                    prompt_embeds=torch.randn(1, text, 24, generator=rng),
                    pooled_prompt_embeds=torch.randn(1, 12, generator=rng),
                )

            rows = [row((32, 48), 5, 0.9), row((32, 48), 5, 0.3), row((32, 48), 9, 0.6)]
            rows.append(row((48, 32), 5, 0.6))
            together = await asyncio.gather(*map(actor.velocity, rows))
            assert batches == [2, 1, 1], batches
            for each, velocity in zip(rows, together, strict=True):
                alone = await actor.velocity(each)
                assert velocity.shape == each["noisy_latents"].shape
                torch.testing.assert_close(velocity, alone)
            return rows[3], together[3]

    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            SD3Transformer2DModel(
                sample_size=4,
                in_channels=4,
                out_channels=4,
                num_layers=2,
                attention_head_dim=8,
                num_attention_heads=2,
                joint_attention_dim=24,
                caption_projection_dim=16,
                pooled_projection_dim=12,
                pos_embed_max_size=8,
                dual_attention_layers=(0,),
                qk_norm="rms_norm",
            ).save_pretrained(directory)
        loader = ModelLoader(pretrained_model_id=directory, dtype="float32")
        last, velocity = Runtime(
            actors={"policy": SD3DiT(loader=loader, micro_batch_size=4)},
            entry=_Check(),
            device="cpu",
            telemetry=Telemetry(output_dir=Path(directory), window_seconds=3600),
            batch_wait_seconds=0.05,
        ).run()
        # Compare the queue and the physical calls independently of the hook.
        windows = (Path(directory) / "rank0.jsonl").read_text().splitlines()
        counts = {
            metric["kind"]: metric["histograms"]["rows"]["buckets"]
            for line in windows
            for metric in json.loads(line)["metrics"]
            if "rows" in metric["histograms"]
        }
        assert counts["batch"] == {"4": 1, "1": 4}, counts
        assert counts["forward"] == {"2": 1, "1": 6}, counts
        # The native call: BCHW latents of the portrait image, time in [0, 1000].
        native = SD3Transformer2DModel.from_pretrained(directory)(
            hidden_states=unpack(last["noisy_latents"], (6, 4), 2),
            timestep=torch.tensor([last["sigma"] * 1000]),
            encoder_hidden_states=last["prompt_embeds"],
            pooled_projections=last["pooled_prompt_embeds"],
            return_dict=False,
        )[0]
        torch.testing.assert_close(velocity, pack(native, 2))
    print("[green]sd3: BCHW round trip, time scale, dense batches ok[/green]")
