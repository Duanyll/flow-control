"""The 32-channel FLUX.2 autoencoder, normalized per 2x2-packed channel.

Its posterior std is large enough to matter, so `distribution` keeps it.
"""

from typing import TYPE_CHECKING, Literal, cast

import torch
from einops import rearrange
from pydantic import PositiveInt
from torch import Tensor

from flow_control.fc2.models.frozen import FrozenModel
from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import actor_registry

from .base import VAE, PosteriorMode

if TYPE_CHECKING:
    from diffusers import AutoencoderKLFlux2


@actor_registry.register("flux2_vae")
class Flux2VAE(FrozenModel, VAE):
    type: Literal["flux2_vae"] = "flux2_vae"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="black-forest-labs/FLUX.2-dev", subfolder="vae"
    )
    patch_size: PositiveInt = 2
    """Side of the square patch whose channels share normalization statistics."""

    def load(self) -> None:
        from diffusers import AutoencoderKLFlux2

        self.install(self.loader.build(AutoencoderKLFlux2))

    @property
    def network(self) -> "AutoencoderKLFlux2":
        return cast("AutoencoderKLFlux2", self.model)

    @property
    def in_channels(self) -> int:
        return self.network.config["in_channels"]

    def pack(self, latents: Tensor) -> Tensor:
        p = self.patch_size
        return rearrange(latents, "b c (h p1) (w p2) -> b (c p1 p2) h w", p1=p, p2=p)

    def unpack(self, latents: Tensor) -> Tensor:
        p = self.patch_size
        return rearrange(latents, "b (c p1 p2) h w -> b c (h p1) (w p2)", p1=p, p2=p)

    def stats(self, device: torch.device) -> tuple[Tensor, Tensor]:
        """Per packed channel `[1, C, 1, 1]` (mean, std); normalization runs in their dtype.

        The batch-norm running statistics, in the model dtype as FLUX.2's pipeline uses them.
        """
        bn = self.network.bn
        # The network builds `bn` with track_running_stats: both buffers exist.
        mean, var = cast(Tensor, bn.running_mean), cast(Tensor, bn.running_var)
        dtype, eps = self.loader.dtype, self.network.config["batch_norm_eps"]
        mean = rearrange(mean, "c -> 1 c 1 1").to(device, dtype)
        std = torch.sqrt(rearrange(var, "c -> 1 c 1 1") + eps).to(device, dtype)
        return mean, std

    def normalize(self, latents: Tensor, shift: bool) -> Tensor:
        """Shift and scale a sample; only scale a standard deviation."""
        mean, std = self.stats(latents.device)
        packed = self.pack(latents).to(mean.dtype)
        return self.unpack((packed - mean if shift else packed) / std)

    def encode_batch(
        self, pixels: Tensor, posterior: PosteriorMode
    ) -> Tensor | tuple[Tensor, Tensor]:
        dist = self.network.encode((2 * pixels - 1).to(self.loader.dtype)).latent_dist
        if posterior == "distribution":
            # The normalization is affine: the std takes the scale alone.
            mean = self.normalize(dist.mean, shift=True)
            return mean, self.normalize(dist.std, shift=False)
        return self.normalize(dist.mode(), shift=True)

    def decode_batch(self, latents: Tensor) -> Tensor:
        mean, std = self.stats(latents.device)
        packed = self.pack(latents).to(mean.dtype) * std + mean
        x = self.unpack(packed).to(self.loader.dtype)
        images = self.network.decode(x, return_dict=False)[0]
        return images.float() / 2 + 0.5


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    from diffusers import AutoencoderKLFlux2
    from rich import print

    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    class _Check(Entry):
        plain: ActorName[Flux2VAE] = Binding("plain", Flux2VAE)
        shifted: ActorName[Flux2VAE] = Binding("shifted", Flux2VAE)

        async def main(self) -> None:
            image = torch.rand(1, 4, 16, 24, generator=torch.Generator().manual_seed(0))
            plain = await self.plain.get().encode(image, "distribution")
            shifted = await self.shifted.get().encode(image, "distribution")
            assert plain.shape == (2, 1, 8, 12) and (plain[1] > 0).all()
            # The statistics shift the mean only; the std takes the scale alone.
            assert not torch.allclose(plain[:1], shifted[:1])
            torch.testing.assert_close(plain[1:], shifted[1:], rtol=0, atol=0)
            mode = await self.shifted.get().encode(image)
            torch.testing.assert_close(mode, shifted[:1], rtol=0, atol=0)
            decoded = await self.shifted.get().decode(mode)
            assert decoded.shape == (1, 3, 16, 24) and decoded.dtype == torch.float32

    # A network filesystem keeps a memory-mapped weight file until it is closed.
    with TemporaryDirectory(ignore_cleanup_errors=True) as d:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = AutoencoderKLFlux2(
                block_out_channels=(8, 8),
                down_block_types=("DownEncoderBlock2D",) * 2,
                up_block_types=("UpDecoderBlock2D",) * 2,
                layers_per_block=1,
                latent_channels=1,
                norm_num_groups=4,
            )
            cast(Tensor, model.bn.running_var).uniform_(0.5, 2)
            model.save_pretrained(f"{d}/plain")
            cast(Tensor, model.bn.running_mean).normal_()
            model.save_pretrained(f"{d}/shifted")
        Runtime(
            actors={
                name: Flux2VAE(
                    loader=ModelLoader(
                        pretrained_model_id=f"{d}/{name}", dtype="float32"
                    )
                )
                for name in ("plain", "shifted")
            },
            entry=_Check(),
            device="cpu",
        ).run()
    print(
        "[green]FLUX.2 keeps the posterior: mean shifted and scaled, std scaled[/green]"
    )
