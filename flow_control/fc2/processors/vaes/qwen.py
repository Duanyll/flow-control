"""Video autoencoders that encode an image as a one-frame clip: Qwen-Image,
Qwen-Image 2.1 and Cosmos3's Wan 2.2 VAE.

Each normalizes per latent channel with the `latents_mean` and `latents_std` of
its config. Every posterior mode returns the mean: the std is below bf16
resolution, except for Qwen-Image-Layered's logvar head, which outputs about 0
(std about 1), so a draw would decode to noise.
"""

from abc import abstractmethod
from typing import TYPE_CHECKING, Literal, cast

import torch
from einops import rearrange
from torch import Tensor

from flow_control.fc2.models.frozen import FrozenModel
from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import actor_registry

from .base import VAE, PosteriorMode

if TYPE_CHECKING:
    from diffusers import (
        AutoencoderKLQwenImage,
        AutoencoderKLQwenImage21,
        AutoencoderKLWan,
    )

    VideoAutoencoder = (
        AutoencoderKLQwenImage | AutoencoderKLQwenImage21 | AutoencoderKLWan
    )


class OneFrameVAE(FrozenModel, VAE):
    """`[B, C, H, W]` images through a `[B, C, 1, H, W]` video autoencoder."""

    @abstractmethod
    def model_class(self) -> "type[VideoAutoencoder]": ...

    def load(self) -> None:
        self.install(self.loader.build(self.model_class()))

    @property
    def network(self) -> "VideoAutoencoder":
        return cast("VideoAutoencoder", self.model)

    def stats(self, like: Tensor) -> tuple[Tensor, Tensor]:
        """Per-channel `[1, C, 1, 1, 1]` (mean, std) on the device and in the dtype of `like`."""
        config = self.network.config
        mean = torch.tensor(config["latents_mean"]).to(like.device, like.dtype)
        std = torch.tensor(config["latents_std"]).to(like.device, like.dtype)
        return rearrange(mean, "c -> 1 c 1 1 1"), rearrange(std, "c -> 1 c 1 1 1")

    def encode_batch(self, pixels: Tensor, posterior: PosteriorMode) -> Tensor:
        clip = rearrange(2 * pixels - 1, "b c h w -> b c 1 h w").to(self.loader.dtype)
        latents = self.network.encode(clip).latent_dist.mode()
        mean, std = self.stats(latents)
        return rearrange((latents - mean) / std, "b c 1 h w -> b c h w")

    def decode_batch(self, latents: Tensor) -> Tensor:
        clip = rearrange(latents, "b c h w -> b c 1 h w")
        mean, std = self.stats(clip)
        clip = (clip * std + mean).to(self.loader.dtype)
        images = self.network.decode(clip, return_dict=False)[0]
        return rearrange(images.float(), "b c 1 h w -> b c h w") / 2 + 0.5


@actor_registry.register("qwen_vae")
class QwenImageVAE(OneFrameVAE):
    """16 channels, 8x. Qwen-Image-Layered's config takes RGBA (`input_channels` 4)."""

    type: Literal["qwen_vae"] = "qwen_vae"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="Qwen/Qwen-Image", subfolder="vae"
    )

    def model_class(self) -> "type[AutoencoderKLQwenImage]":
        from diffusers import AutoencoderKLQwenImage

        return AutoencoderKLQwenImage

    @property
    def in_channels(self) -> int:
        return self.network.config["input_channels"]


@actor_registry.register("qwen21_vae")
class QwenImage21VAE(OneFrameVAE):
    """64 channels, 16x, RGBA in its released config."""

    type: Literal["qwen21_vae"] = "qwen21_vae"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="Qwen/Qwen-Image-2.1", subfolder="vae"
    )

    def model_class(self) -> "type[AutoencoderKLQwenImage21]":
        from diffusers import AutoencoderKLQwenImage21

        return AutoencoderKLQwenImage21

    @property
    def in_channels(self) -> int:
        return self.network.config["in_channels"]


@actor_registry.register("cosmos3_vae")
class Cosmos3VAE(OneFrameVAE):
    """The Wan 2.2 TI2V autoencoder: 48 channels, 16x."""

    type: Literal["cosmos3_vae"] = "cosmos3_vae"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="nvidia/Cosmos3-Nano", subfolder="vae"
    )

    def model_class(self) -> "type[AutoencoderKLWan]":
        from diffusers import AutoencoderKLWan

        return AutoencoderKLWan

    @property
    def in_channels(self) -> int:
        # The config says 12: the network pixel-shuffles 2x2 before its first conv.
        return 3


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    from diffusers import AutoencoderKLQwenImage, AutoencoderKLWan
    from rich import print

    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    mean, std = [0.5, -1.0, 0.25, 2.0], [2.0, 0.5, 1.5, 3.0]

    class _Check(Entry):
        unit: ActorName[QwenImageVAE] = Binding("unit", QwenImageVAE)
        layered: ActorName[QwenImageVAE] = Binding("layered", QwenImageVAE)
        cosmos3: ActorName[Cosmos3VAE] = Binding("cosmos3", Cosmos3VAE)

        async def main(self) -> None:
            rgb = torch.rand(1, 3, 16, 24, generator=torch.Generator().manual_seed(0))
            layered = self.layered.get()
            raw = await self.unit.get().encode(rgb)
            # An RGB image gains an opaque alpha for the RGBA config.
            latents = await layered.encode(rgb, "distribution")
            assert layered.in_channels == 4 and latents.shape == (1, 4, 8, 12)
            shift = torch.tensor(mean).view(1, 4, 1, 1)
            scale = torch.tensor(std).view(1, 4, 1, 1)
            torch.testing.assert_close(latents, (raw - shift) / scale)
            decoded = await layered.decode(latents)
            assert decoded.shape == (1, 4, 16, 24) and decoded.dtype == torch.float32
            # The Wan VAE's config counts the 2x2-shuffled channels; it takes RGB.
            cosmos3 = self.cosmos3.get()
            rgba = torch.cat([rgb, torch.rand(1, 1, 16, 24)], dim=1)
            assert cosmos3.in_channels == 3
            assert (await cosmos3.encode(rgba)).shape == (1, 4, 2, 3)

    # A network filesystem keeps a memory-mapped weight file until it is closed.
    with TemporaryDirectory(ignore_cleanup_errors=True) as d:
        small = {"base_dim": 8, "z_dim": 4, "num_res_blocks": 1}
        qwen = {**small, "dim_mult": [1, 2], "temperal_downsample": [False]}
        for name, stats in (("unit", ([0.0] * 4, [1.0] * 4)), ("layered", (mean, std))):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0)
                AutoencoderKLQwenImage(
                    **qwen,
                    input_channels=4,
                    latents_mean=stats[0],
                    latents_std=stats[1],
                ).save_pretrained(f"{d}/{name}")
        AutoencoderKLWan(
            **small,
            decoder_base_dim=8,
            dim_mult=[1, 2, 2],
            temperal_downsample=[False, False],
            in_channels=12,
            out_channels=12,
            is_residual=True,
            patch_size=2,
            latents_mean=mean,
            latents_std=std,
        ).save_pretrained(f"{d}/cosmos3")

        def loader(name: str) -> ModelLoader:
            return ModelLoader(pretrained_model_id=f"{d}/{name}", dtype="float32")

        Runtime(
            actors={
                "unit": QwenImageVAE(loader=loader("unit")),
                "layered": QwenImageVAE(loader=loader("layered")),
                "cosmos3": Cosmos3VAE(loader=loader("cosmos3")),
            },
            entry=_Check(),
            device="cpu",
        ).run()
    print("[green]one-frame VAEs: config statistics and input channels ok[/green]")
