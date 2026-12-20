"""Krea 2: one single-stream sequence of the fused Qwen3-VL text, then the packed image latents."""

from __future__ import annotations

from typing import Any, ClassVar, Literal, cast

import torch
from einops import rearrange
from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry

from ..dit import DenseDiT, collate
from ..loader import ModelLoader

KREA2_RAW = "krea/Krea-2-Raw"
KREA2_TURBO = "krea/Krea-2-Turbo"


def position_ids(text: int, size: tuple[int, int], device: torch.device) -> Tensor:
    """`(text + h*w, 3)` fp32 rotary coordinates of the joint sequence: every
    text token at the origin, image token `(i, j)` at `(0, i, j)` of its grid
    (VAE stride 8, 2x2 packing)."""
    h, w = size[0] // 16, size[1] // 16
    grid = torch.zeros(h, w, 3, device=device)
    grid[..., 1] = torch.arange(h, device=device)[:, None]
    grid[..., 2] = torch.arange(w, device=device)
    image = rearrange(grid, "h w c -> (h w) c")
    return torch.cat([torch.zeros(text, 3, device=device), image])


@actor_registry.register("krea2")
class Krea2DiT(DenseDiT):
    """Krea 2 Raw, undistilled, sampled with true CFG.

    The text is twelve stacked Qwen3-VL layers, `prompt_embeds` `[1, L, 12, D]`,
    which the transformer fuses itself, and the bool `prompt_embeds_mask`
    `[1, L]` that keeps the padding out of every attention. Rows share a
    forward on image size and text length; their masks and sigmas may differ.
    """

    type: Literal["krea2"] = "krea2"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id=KREA2_RAW, subfolder="transformer"
    )
    condition_keys: ClassVar[frozenset[str]] = frozenset(
        {"prompt_embeds", "prompt_embeds_mask"}
    )
    # The attention projections of the transformer blocks. The suffixes also
    # match the attention of the text fusion blocks.
    lora_target_modules: ClassVar[tuple[str, ...]] = (
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_gate",
        "attn.to_out.0",
    )

    def model_class(self) -> type[Any]:
        from diffusers import Krea2Transformer2DModel

        return Krea2Transformer2DModel

    def _layout(self, row: Row) -> tuple:
        return tuple(row["image_size"]), row["prompt_embeds"].shape[1]

    def _padding(self) -> Row:
        """One image token and one unmasked text token visit every block."""
        cfg = cast(Any, self.selected_model).config

        def zeros(*shape: int) -> Tensor:
            return torch.zeros(shape, device=self.device, dtype=self.loader.dtype)

        return Row(
            image_size=(16, 16),
            sigma=0.5,
            noisy_latents=zeros(1, 1, cfg["in_channels"]),
            prompt_embeds=zeros(1, 1, cfg["num_text_layers"], cfg["text_hidden_dim"]),
            prompt_embeds_mask=torch.ones(1, 1, device=self.device, dtype=torch.bool),
        )

    def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
        size = tuple(rows[0]["image_size"])
        text = collate(rows, "prompt_embeds", x.dtype)
        ids = position_ids(text.shape[1], size, x.device)
        if len(ids) - text.shape[1] != x.shape[1]:
            raise ValueError(
                f"image_size {size} expects {len(ids) - text.shape[1]} packed latents, got {x.shape[1]}"
            )
        return self.selected_model(
            hidden_states=x,
            encoder_hidden_states=text,
            timestep=sigma.to(x.dtype),
            position_ids=ids,
            encoder_attention_mask=collate(rows, "prompt_embeds_mask", torch.bool),
            return_dict=False,
        )[0]


@actor_registry.register("krea2_turbo")
class Krea2TurboDiT(Krea2DiT):
    """Krea 2 Turbo, distilled to 8 steps without guidance. The forward is
    Raw's; how it is sampled is the sampler's concern."""

    type: Literal["krea2_turbo"] = "krea2_turbo"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id=KREA2_TURBO, subfolder="transformer"
    )


if __name__ == "__main__":
    import asyncio
    from tempfile import TemporaryDirectory

    from diffusers import Krea2Transformer2DModel
    from rich import print

    from flow_control.fc2.models.dit import DiT
    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    ids = position_ids(3, (32, 48), torch.device("cpu"))
    # Text at the origin, then the 2 x 3 image grid row by row.
    assert ids.shape == (3 + 6, 3) and ids[:3].abs().sum() == 0
    assert ids[3 + 5].tolist() == [0.0, 1.0, 2.0]

    def mask(length: int, real: int) -> Tensor:
        return (torch.arange(length) < real)[None]

    class _Check(Entry):
        policy: ActorName[DiT] = Binding("policy", DiT)

        async def main(self) -> None:
            actor = self.policy.get()
            sizes: list[int] = []
            actor.model.register_forward_pre_hook(
                lambda module, args, kwargs: sizes.append(len(kwargs["hidden_states"])),
                with_kwargs=True,
            )
            rng = torch.Generator().manual_seed(0)
            embeds = torch.randn(1, 6, 3, 32, generator=rng)

            def make(size: tuple[int, int], real: int, sigma: float) -> Row:
                tokens = size[0] * size[1] // 256
                return Row(
                    image_size=size,
                    sigma=sigma,
                    noisy_latents=torch.randn(1, tokens, 16, generator=rng),
                    prompt_embeds=embeds,
                    prompt_embeds_mask=mask(6, real),
                )

            rows = [
                make((32, 48), 6, 0.9),
                make((32, 48), 2, 0.3),
                make((48, 32), 4, 0.6),
            ]
            together = await asyncio.gather(*map(actor.velocity, rows))
            # Rows of one size and text length share a forward, masks apart.
            assert sizes == [2, 1], sizes
            alone = [await actor.velocity(row) for row in rows]
            for row, velocity, single in zip(rows, together, alone, strict=True):
                assert velocity.shape == row["noisy_latents"].shape
                torch.testing.assert_close(velocity, single)
            # Masked tokens are not read: other values there change nothing.
            noisy = embeds.clone()
            noisy[:, 2:] = torch.randn(1, 4, 3, 32, generator=rng)
            other = await actor.velocity(rows[1] | {"prompt_embeds": noisy})
            torch.testing.assert_close(other, alone[1])
            longer = await actor.velocity(rows[1] | {"prompt_embeds_mask": mask(6, 3)})
            assert not torch.allclose(longer, alone[1])

    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            Krea2Transformer2DModel(
                in_channels=16,
                num_layers=2,
                attention_head_dim=16,
                num_attention_heads=2,
                num_key_value_heads=1,
                intermediate_size=32,
                timestep_embed_dim=16,
                text_hidden_dim=32,
                num_text_layers=3,
                text_num_attention_heads=2,
                text_num_key_value_heads=2,
                text_intermediate_size=32,
                num_layerwise_text_blocks=1,
                num_refiner_text_blocks=1,
                axes_dims_rope=(4, 6, 6),
            ).save_pretrained(directory)
        # The skeleton carries the real state layout, the norms in fp32.
        loader = ModelLoader(pretrained_model_id=directory, dtype="bfloat16")
        real = Krea2DiT(loader=loader).build_model(loader, meta=False)
        meta = Krea2DiT(loader=loader).build_model(loader, meta=True)
        layout = {k: (v.shape, v.dtype) for k, v in real.state_dict().items()}
        assert {k: (v.shape, v.dtype) for k, v in meta.state_dict().items()} == layout
        assert layout["transformer_blocks.0.norm1.weight"][1] == torch.float32
        assert layout["transformer_blocks.0.attn.to_q.weight"][1] == torch.bfloat16
        dit = Krea2TurboDiT(
            loader=ModelLoader(pretrained_model_id=directory, dtype="float32"),
            micro_batch_size=3,
        )
        Runtime(
            actors={"policy": dit}, entry=_Check(), device="cpu", batch_wait_seconds=1
        ).run()
    print("[green]krea2: positions, skeleton layout, masks, dense batches ok[/green]")
