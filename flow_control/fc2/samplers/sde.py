"""Flow SDE Euler. A trajectory may keep its own immutable replay points."""

import math
from dataclasses import dataclass
from typing import Literal

import torch
from pydantic import PositiveFloat
from torch import Tensor

from flow_control.fc2.runtime import Row

from . import (
    BaseTransition,
    ModelPrediction,
    Predict,
    Prediction,
    Velocity,
    transition_registry,
)


@dataclass(frozen=True, slots=True)
class GaussianStep:
    mean: Tensor
    scale: Tensor
    diffusion: Tensor

    def log_prob(self, sample: Tensor) -> Tensor:
        z = (sample.detach().float() - self.mean) / self.scale
        return (
            -0.5 * z.square() - self.scale.log() - 0.5 * math.log(2 * math.pi)
        ).mean()


@transition_registry.register("sde_euler")
class SdeEulerTransition(BaseTransition):
    type: Literal["sde_euler"] = "sde_euler"
    eta: PositiveFloat = 0.5
    prediction: Prediction = ModelPrediction()

    @property
    def extra_inputs(self) -> set[str]:
        return super().extra_inputs | {"sampling_seed"}

    def distribution(self, point: Row, velocity: Tensor) -> GaussianStep:
        x = point["noisy_latents"].float()
        sigma = x.new_tensor(point["sigma"])
        end = x.new_tensor(point["sigma_next"])
        dt = end - sigma
        # At the noise endpoint, use the next grid point for the denominator.
        denom = end if point["sigma"] == 1 else sigma
        diffusion = self.eta * torch.sqrt(sigma / (1 - denom))
        correction = diffusion.square() / (2 * sigma)
        mean = (
            x * (1 + correction * dt)
            + velocity.float() * (1 + correction * (1 - sigma)) * dt
        )
        return GaussianStep(mean, diffusion * torch.sqrt(-dt), diffusion)

    def start(
        self,
        velocity: Velocity,
        *,
        generator: torch.Generator | None = None,
        record: list[Row] | None = None,
    ) -> Predict:
        predict = self.prediction.start(velocity)

        async def step(point: Row) -> Tensor:
            nonlocal generator
            x = point["noisy_latents"]
            if generator is None and "sampling_seed" in point:
                generator = torch.Generator(x.device).manual_seed(
                    point["sampling_seed"]
                )
            v = await predict(point)
            if not 0 < point["sigma_next"] < point["sigma"]:
                return x + (point["sigma_next"] - point["sigma"]) * v
            dist = self.distribution(point, v)
            sample = dist.mean + dist.scale * torch.randn(
                x.shape, generator=generator, device=x.device, dtype=torch.float32
            )
            if record is not None:
                record.append(
                    point.pick("noisy_latents", "sigma", "sigma_next")
                    | {"next_latents": sample, "log_prob": dist.log_prob(sample)}
                )
            return sample

        return step
