"""FLUX.1 conventions shared by all tasks that use these weights."""

import asyncio
from typing import Literal

import torch
from einops import rearrange
from pydantic import Field, field_validator
from torch import Tensor

from flow_control.fc2.runtime import ActorName, Row, current, upload
from flow_control.utils.resize import ResolutionList, resize_to_closest_resolution

from .base import BasePreset, preset_registry
from .encoders import CLIPTextEncoder, Flux1VAE, T5TextEncoder

_WIDE = [
    (672, 1568),
    (688, 1504),
    (720, 1456),
    (752, 1392),
    (800, 1328),
    (832, 1248),
    (880, 1184),
    (944, 1104),
]


@preset_registry.register("flux1")
class Flux1Preset(BasePreset):
    type: Literal["flux1"] = "flux1"
    t5: ActorName[T5TextEncoder] | None = Field(default="t5", validate_default=True)
    clip: ActorName[CLIPTextEncoder] | None = Field(
        default="clip", validate_default=True
    )
    vae: ActorName[Flux1VAE] = Field(default="vae", validate_default=True)
    preferred_resolutions: ResolutionList = [
        *_WIDE,
        (1024, 1024),
        *((w, h) for h, w in reversed(_WIDE)),
    ]

    @staticmethod
    def _check_size(size: tuple[int, int]) -> None:
        if len(size) != 2 or any(
            not isinstance(n, int) or n <= 0 or n % 16 for n in size
        ):
            raise ValueError(
                f"FLUX.1 needs height and width in positive multiples of 16, got {size!r}"
            )

    @field_validator("preferred_resolutions")
    @classmethod
    def check_resolutions(cls, sizes: ResolutionList) -> ResolutionList:
        if not sizes:
            raise ValueError("FLUX.1 needs at least one preferred resolution")
        for size in sizes:
            cls._check_size(size)
        return sizes

    async def encode_prompt(self, prompt: str) -> Row:
        if self.t5 is None or self.clip is None:
            raise ValueError("FLUX.1 needs both t5 and clip to encode a raw prompt")
        async with asyncio.TaskGroup() as tasks:
            text = tasks.create_task(self.t5.get().encode(prompt))
            pooled = tasks.create_task(self.clip.get().encode(prompt))
        return Row(prompt_embeds=text.result(), pooled_prompt_embeds=pooled.result())

    async def encode_image(self, image: Tensor) -> Row:
        # PlainDirectorySource stores bf16. FC1's ImageTensor promotes it
        # before interpolation and normalization, then the VAE casts once.
        # Resize locally. The selected VAE may have no device on this rank.
        resized = resize_to_closest_resolution(
            upload(image, current().world.device).float(), self.preferred_resolutions
        )
        latent = await self.vae.get().encode(resized)
        return Row(
            image_size=tuple(resized.shape[-2:]),
            clean_latents=rearrange(
                latent, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2
            ),
        )

    def cost(self, row: Row) -> int:
        return row["clean_latents"].shape[1] + row["prompt_embeds"].shape[1]

    def noise(self, size: tuple[int, int], seed: int) -> Tensor:
        self._check_size(size)
        h, w = size
        return torch.randn(
            1,
            (h // 16) * (w // 16),
            64,
            generator=torch.Generator().manual_seed(seed),
            dtype=torch.float32,
            device="cpu",
        )

    async def decode_image(self, latents: Tensor, size: tuple[int, int]) -> Tensor:
        h, w = size
        z = rearrange(
            latents,
            "b (h w) (c ph pw) -> b c (h ph) (w pw)",
            h=h // 16,
            w=w // 16,
            ph=2,
            pw=2,
        )
        return await self.vae.get().decode(z)
