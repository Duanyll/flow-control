"""Model-specific encodings, independent of the task that requests them."""

import asyncio
from typing import Annotated, Any, Literal

import torch
from einops import rearrange
from pydantic import Field, SerializeAsAny, field_validator
from torch import Tensor

from flow_control.fc2.runtime import ActorName, Binding, Config, Row, current, upload
from flow_control.utils.registry import Registry, RegistryUnion
from flow_control.utils.resize import ResolutionList, resize_to_closest_resolution

from .encoders import CLIP, T5, Flux1VAE


class BasePreset(Config):
    async def encode_prompt(self, prompt: str) -> Row:
        raise NotImplementedError

    async def encode_image(self, image: Tensor) -> Row:
        raise NotImplementedError

    def cost(self, row: Row) -> int:
        return row["clean_latents"].shape[1] + row["prompt_embeds"].shape[1]

    def encoder_configs(self) -> dict[str, Any]:
        """The effective declarations behind actor names, for cache provenance."""
        return {
            value.name: value.get().model_dump(mode="json")
            for key in type(self).model_fields
            if isinstance(value := getattr(self, key), Binding)
        }


preset_registry = Registry("fc2.preset", base=BasePreset)
Preset = SerializeAsAny[Annotated[BasePreset, RegistryUnion(preset_registry, "type")]]


# Same center-crop buckets as the FC1 FLUX.1 preset. Importing the FC1
# processors package would also register all the previous model families.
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


class Flux1Text(Config):
    """Prompt conditioning needs just the two text encoders."""

    t5: ActorName[T5] = Field(default="t5", validate_default=True)
    clip: ActorName[CLIP] = Field(default="clip", validate_default=True)

    async def encode_prompt(self, prompt: str) -> Row:
        async with asyncio.TaskGroup() as tasks:
            text = tasks.create_task(self.t5.get().encode(prompt))
            pooled = tasks.create_task(self.clip.get().encode(prompt))
        return Row(prompt_embeds=text.result(), pooled_prompt_embeds=pooled.result())


class Flux1Decode(Config):
    """Packed FLUX.1 latent layout. Cached conditions only need this binding."""

    type: Literal["flux1"] = "flux1"
    vae: ActorName[Flux1VAE] = Field(default="vae", validate_default=True)

    def noise(self, size: tuple[int, int], seed: int) -> Tensor:
        h, w = size
        return torch.randn(
            1,
            (h // 16) * (w // 16),
            64,
            generator=torch.Generator().manual_seed(seed),
            dtype=torch.float32,
            device="cpu",
        )

    async def __call__(self, latents: Tensor, size: tuple[int, int]) -> Tensor:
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


@preset_registry.register("flux1")
class Flux1Preset(Flux1Text, BasePreset):
    type: Literal["flux1"] = "flux1"
    vae: ActorName[Flux1VAE] = Field(default="vae", validate_default=True)
    preferred_resolutions: ResolutionList = [
        *_WIDE,
        (1024, 1024),
        *((w, h) for h, w in reversed(_WIDE)),
    ]

    @field_validator("preferred_resolutions")
    @classmethod
    def check_resolutions(cls, sizes: ResolutionList) -> ResolutionList:
        if not sizes or any(n <= 0 or n % 16 for pair in sizes for n in pair):
            raise ValueError("FLUX.1 resolutions need positive multiples of 16")
        return sizes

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
