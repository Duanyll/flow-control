"""Regenerate the masked region of an image from a prompt and keep the rest."""

import asyncio
from typing import ClassVar, Literal

import torch.nn.functional as F
from einops import rearrange, reduce
from torch import Tensor

from flow_control.fc2.models.latents import pack
from flow_control.fc2.runtime import Row

from ..base import BaseProcessor, require, task_registry
from ..prompts.templates import DEFAULT_T2I_CAPTION, PromptStr


@task_registry.register("inpaint")
class InpaintProcessor(BaseProcessor):
    """`inpaint_latents` encode the source image with `condition_posterior`.
    Training is self-supervised: the clean image is also the source."""

    task: Literal["inpaint"] = "inpaint"
    caption_prompt: PromptStr = DEFAULT_T2I_CAPTION
    """What `llm` is asked about a training image that comes without a prompt."""
    posterior_fields: ClassVar[tuple[str, ...]] = ("clean_latents", "inpaint_latents")

    def mask(self, mask: Tensor, size: tuple[int, int]) -> Row:
        """`inpaint_mask`, the `[1, H, W]` luminance of an L, LA, RGB or RGBA
        mask fit to `size`, white where the image is regenerated; and
        `inpaint_mask_latents`, the luminance at latent resolution packed like
        the latents, `[1, tokens, patch_size ** 2]`, keeping the detail within
        a token."""
        mask = self.preset.resize_to(mask, size)
        channels = mask.shape[1]
        if channels in (1, 2):
            luminance = mask[:, 0]
        elif channels in (3, 4):
            luminance = reduce(mask[:, :3], "b c h w -> b h w", "mean")
        else:
            raise ValueError(
                "Inpaint masks must have 1 (L), 2 (LA), 3 (RGB), or 4 (RGBA) "
                f"channels, got shape {tuple(mask.shape)}."
            )
        scale = self.preset.vae_scale_factor
        latent = F.interpolate(
            rearrange(luminance, "b h w -> b 1 h w"),
            size=(size[0] // scale, size[1] // scale),
            mode="bilinear",
            align_corners=False,
        )
        return Row(
            inpaint_mask=luminance,
            inpaint_mask_latents=pack(latent, self.preset.patch_size),
        )

    async def prepare_training_row(self, row: Row) -> Row:
        require(row, "clean_image", "inpaint_mask")
        preset = self.preset
        image = preset.resize_image(row["clean_image"])
        size = (image.shape[2], image.shape[3])
        mask = self.mask(row["inpaint_mask"], size)
        prompt = await self.caption(row, image, self.caption_prompt)
        async with asyncio.TaskGroup() as tasks:
            clean = tasks.create_task(
                preset.encode_latents(image, preset.target_posterior)
            )
            source = tasks.create_task(
                preset.encode_latents(image, preset.condition_posterior)
            )
            conditions = tasks.create_task(
                self.encode_prompts(prompt, self.negative_prompt())
            )
        prepared = (
            conditions.result()
            | mask
            | {
                "image_size": size,
                "clean_latents": clean.result(),
                "inpaint_latents": source.result(),
            }
        )
        return prepared | {"key": row["key"], "cost": self.cost(prepared)}

    async def prepare_inference_row(self, row: Row) -> Row:
        """The source image decides the size. The row keeps it resized."""
        require(row, "prompt", "inpaint_image", "inpaint_mask")
        preset = self.preset
        image = preset.resize_image(row["inpaint_image"])
        size = (image.shape[2], image.shape[3])
        mask = self.mask(row["inpaint_mask"], size)
        async with asyncio.TaskGroup() as tasks:
            source = tasks.create_task(
                preset.encode_latents(image, preset.condition_posterior)
            )
            conditions = tasks.create_task(
                self.encode_prompts(
                    row["prompt"], self.negative_prompt(row.get("negative_prompt"))
                )
            )
        return (
            row
            | conditions.result()
            | mask
            | {
                "inpaint_image": image,
                "image_size": size,
                "inpaint_latents": source.result(),
            }
        )


if __name__ == "__main__":
    from collections.abc import Sequence

    import torch
    from rich import print

    from flow_control.fc2.processors import base as package
    from flow_control.fc2.processors.vaes.base import PosteriorMode
    from flow_control.fc2.processors.vaes.identity import IdentityVAE
    from flow_control.fc2.runtime import Entry, Runtime

    @package.preset_registry.register("toy")
    class _Toy(package.BasePreset):
        """Pixels as latents at a quarter of the size."""

        type: Literal["toy"] = "toy"
        vae_scale_factor: int = 4
        patch_size: int = 1
        multiple_of: int = 16
        latent_channels: int = 3

        async def encode_latents(
            self, image: Tensor, posterior: PosteriorMode = "mode"
        ) -> Tensor:
            latents = await self.vae.get().encode(image[..., ::4, ::4], posterior)
            return pack(latents, self.patch_size)

        async def encode_prompt(
            self,
            prompt: str,
            images: Sequence[Tensor] = (),
            system_prompt: str | None = None,
        ) -> Row:
            return Row(prompt_embeds=torch.zeros(1, len(prompt), 4))

    class _Check(Entry):
        async def main(self) -> None:
            task = InpaintProcessor.model_validate({"preset": "toy"})
            # Left half white, as L, LA, RGB and RGBA (alpha ignored).
            white = torch.zeros(1, 1, 16, 32)
            white[..., :16] = 1
            for mask in (white, white.repeat(1, 3, 1, 1)):
                for alpha in ((), (torch.rand(1, 1, 16, 32),)):
                    fields = task.mask(torch.cat([mask, *alpha], 1), (16, 32))
                    assert torch.equal(fields["inpaint_mask"], white[:, 0])
                    latent = fields["inpaint_mask_latents"]
                    assert latent.shape == (1, 32, 1)
                    grid = rearrange(latent, "1 (h w) 1 -> h w", h=4)
                    assert grid[:, :4].eq(1).all() and grid[:, 4:].eq(0).all()
            image = torch.rand(1, 3, 16, 32)
            request = Row(
                key="a", prompt="hat", inpaint_image=image, inpaint_mask=white
            )
            row = await task.prepare_inference_row(request)
            assert row["image_size"] == (16, 32) and row["prompt"] == "hat"
            torch.testing.assert_close(
                row["inpaint_latents"], pack(image[..., ::4, ::4] * 2 - 1, 1)
            )
            trained = await task.prepare_training_row(
                Row(key="b", prompt="hat", clean_image=image, inpaint_mask=white)
            )
            assert torch.equal(trained["clean_latents"], trained["inpaint_latents"])
            assert trained["cost"] == 32 + 3
            try:
                task.mask(torch.ones(1, 5, 16, 32), (16, 32))
            except ValueError as error:
                assert "shape (1, 5, 16, 32)" in str(error)
            else:
                raise AssertionError("a 5-channel mask must be rejected")

    vae = IdentityVAE(dtype="float32", scaling=1.0)
    Runtime(device="cpu", actors={"vae": vae}, entry=_Check()).run()
    print("[green]inpaint: luminance masks, packed mask latents, rows ok[/green]")
