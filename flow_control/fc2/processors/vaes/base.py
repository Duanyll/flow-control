"""What every image autoencoder exports. Images of one shape share a forward."""

from abc import ABC, abstractmethod
from typing import Literal

import torch
from pydantic import PositiveInt
from torch import Tensor

from flow_control.fc2.runtime import Actor, op, rpc
from flow_control.utils.tensor import ensure_alpha_channel, remove_alpha_channel

PosteriorMode = Literal["mode", "distribution"]
"""`mode` returns the posterior mean. `distribution` returns the mean and the
standard deviation stacked on the first dimension, so that each use of a cached
row can draw its own latent with `models.latents.sample_posteriors`. A VAE whose
standard deviation vanishes in its dtype returns the mean for both."""


class VAE(Actor, ABC):
    """Pixels in `[0, 1]` to normalized latents and back.

    An autoencoder with a network subclasses `FrozenModel, VAE`; one without
    weights, such as a pixel-space identity, subclasses `VAE` alone.
    """

    micro_batch_size: PositiveInt = 1

    @property
    def in_channels(self) -> int:
        """3 drops an alpha channel before encoding, 4 adds an opaque one."""
        return 3

    @rpc
    async def encode(self, image: Tensor, posterior: PosteriorMode = "mode") -> Tensor:
        """`[1, C, H, W]` latents, or `[2, C, H, W]` (mean, std) for a kept posterior."""
        return await self._encode((tuple(image.shape[1:]), posterior), image)

    @rpc
    async def decode(self, latent: Tensor) -> Tensor:
        """`[1, C, H, W]` fp32 pixels in `[0, 1]`."""
        return await self._decode(tuple(latent.shape[1:]), latent)

    @abstractmethod
    def encode_batch(
        self, pixels: Tensor, posterior: PosteriorMode
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Device thread. `[B, in_channels, H, W]` pixels in `[0, 1]` to normalized
        `[B, ...]` latents, or to their (mean, std) when the posterior is kept."""

    @abstractmethod
    def decode_batch(self, latents: Tensor) -> Tensor:
        """Device thread. Normalized `[B, ...]` latents to `[B, C, H, W]` pixels."""

    @op.batch(limit="micro_batch_size")
    @torch.no_grad()
    def _encode(
        self, mode: tuple[tuple[int, ...], PosteriorMode], images: list[Tensor]
    ) -> list[Tensor]:
        adapt = remove_alpha_channel if self.in_channels == 3 else ensure_alpha_channel
        encoded = self.encode_batch(torch.cat([adapt(x) for x in images]), mode[1])
        if isinstance(encoded, tuple):
            mean, std = encoded
            return [
                torch.cat(pair)
                for pair in zip(mean.split(1), std.split(1), strict=True)
            ]
        return list(encoded.split(1))

    @op.batch(limit="micro_batch_size")
    @torch.no_grad()
    def _decode(self, shape: tuple[int, ...], latents: list[Tensor]) -> list[Tensor]:
        images = self.decode_batch(torch.cat(latents))
        return list(images.float().clamp(0, 1).split(1))
