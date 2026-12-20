"""Pixel space as the latent space, for pixel-space DiTs. No weights."""

from typing import Literal

import torch
from pydantic import Field
from torch import Tensor

from flow_control.fc2.runtime import actor_registry
from flow_control.utils.types import TorchDType

from .base import VAE, PosteriorMode


@actor_registry.register("identity_vae")
class IdentityVAE(VAE):
    """Maps `[0, 1]` pixels to `(2x - 1) * scaling`.

    Absorbing the model's noise scale into `scaling` turns a scaled-noise pixel
    flow into a unit-noise rectified flow in latent space: with `scaling = 1/8`,
    HiDream-O1's `x_t = (1-t) x0 + t (8 eps)` becomes `z_t = (1-t) z0 + t eps`
    for `z = x/8`, so the framework's unit-noise assumptions hold unchanged. The
    DiT multiplies by `1/scaling` before feeding pixels to its network. There is
    no posterior: every mode returns the same latents.
    """

    type: Literal["identity_vae"] = "identity_vae"
    dtype: TorchDType = Field(default="bfloat16", validate_default=True)
    """The dtype of the encoded latents."""
    scaling: float = 0.125

    def encode_batch(self, pixels: Tensor, posterior: PosteriorMode) -> Tensor:
        return (pixels.to(self.dtype) * 2 - 1) * self.scaling

    def decode_batch(self, latents: Tensor) -> Tensor:
        return (latents.float() / self.scaling + 1) / 2


if __name__ == "__main__":
    from rich import print

    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime, current
    from flow_control.utils.tensor import remove_alpha_channel

    class _Check(Entry):
        vae: ActorName[VAE] = Binding("vae", VAE)

        async def main(self) -> None:
            vae = self.vae.get()
            image = torch.rand(1, 4, 8, 8, generator=torch.Generator().manual_seed(0))
            rgb = remove_alpha_channel(image)
            latents = await vae.encode(image, "distribution")
            assert latents.shape == (1, 3, 8, 8) and latents.dtype == torch.float32
            torch.testing.assert_close(latents, (rgb * 2 - 1) * 0.5, rtol=0, atol=0)
            # Nothing to move: sleeping and waking need no module.
            async with current().placement("idle"):
                pass
            torch.testing.assert_close(await vae.decode(latents), rgb)
            far = await vae.decode(latents * 4)
            assert far.min() == 0 and far.max() == 1 and far.dtype == torch.float32

    Runtime(
        actors={"vae": IdentityVAE(scaling=0.5, dtype=torch.float32)},
        entry=_Check(),
        placements={"idle": {}},
        device="cpu",
    ).run()
    print("[green]identity latents, clamped decode and weightless sleep ok[/green]")
