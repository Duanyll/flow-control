"""The 16-channel FLUX.1 autoencoder with its shift and scale."""

from typing import TYPE_CHECKING, Literal, cast

from torch import Tensor

from flow_control.fc2.models.frozen import FrozenModel
from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import actor_registry

from .base import VAE, PosteriorMode

if TYPE_CHECKING:
    from diffusers import AutoencoderKL


@actor_registry.register("flux1_vae")
class Flux1VAE(FrozenModel, VAE):
    type: Literal["flux1_vae"] = "flux1_vae"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="black-forest-labs/FLUX.1-dev", subfolder="vae"
    )

    def load(self) -> None:
        from diffusers import AutoencoderKL

        self.install(self.loader.build(AutoencoderKL))

    def encode_batch(self, pixels: Tensor, posterior: PosteriorMode) -> Tensor:
        model = cast("AutoencoderKL", self.model)
        # The posterior std is below bf16 resolution. Every mode is the mean.
        x = model.encode((2 * pixels - 1).to(self.loader.dtype)).latent_dist.mode()
        return (x - model.config["shift_factor"]) * model.config["scaling_factor"]

    def decode_batch(self, latents: Tensor) -> Tensor:
        model = cast("AutoencoderKL", self.model)
        x = latents.float() / model.config["scaling_factor"]
        x = x + model.config["shift_factor"]
        images = model.decode(x.to(self.loader.dtype), return_dict=False)[0]
        return images.float() / 2 + 0.5
