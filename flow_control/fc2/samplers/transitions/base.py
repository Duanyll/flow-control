"""One prediction, then a step whose stochastic form is Gaussian."""

import math
from abc import abstractmethod
from dataclasses import dataclass

from torch import Tensor

from flow_control.fc2.runtime import Row

from ..base import (
    STEP_KEYS,
    BaseTransition,
    Predict,
    Prediction,
    Velocity,
    randn,
)
from ..predictions.model import ModelPrediction


@dataclass(frozen=True, slots=True)
class GaussianStep:
    mean: Tensor
    scale: Tensor
    """Standard deviation of the noise the step adds to its mean."""
    diffusion: Tensor
    """What the KL between two means of this step divides by."""


class GaussianTransition(BaseTransition):
    """A family implements `distribution`. The step itself, its recording for a
    replay and the row its prediction sees are shared.

    A step is stochastic when `eta` is nonzero and it ends strictly inside the
    schedule. Any other step takes `deterministic`.
    """

    eta: float = 0.0
    prediction: Prediction = ModelPrediction()

    @property
    def extra_inputs(self) -> set[str]:
        return super().extra_inputs | ({"sampling_seed"} if self.eta else set())

    def stochastic(self, point: Row) -> bool:
        return self.eta != 0 and 0 < point["sigma_next"] < point["sigma"]

    @abstractmethod
    def distribution(self, point: Row, velocity: Tensor) -> GaussianStep:
        """Moments of the next latents at a stochastic step, in fp32. Replay
        calls it again with the velocity of the policy being trained."""

    def deterministic(self, point: Row, velocity: Tensor) -> Tensor:
        x = point["noisy_latents"]
        return x + velocity * (
            x.new_tensor(point["sigma_next"]) - x.new_tensor(point["sigma"])
        )

    def noise(self, point: Row) -> Tensor:
        return randn(point)

    def log_prob(self, step: GaussianStep, sample: Tensor) -> Tensor:
        """Mean log density of `sample`. Gradients reach the moments only."""
        z = (sample.detach().float() - step.mean) / step.scale
        return (
            -0.5 * z.square() - step.scale.log() - 0.5 * math.log(2 * math.pi)
        ).mean()

    def kappa(self, point: Row) -> float | None:
        """The CFG++ factor of this step. None where the step defines none."""
        return None

    def start(self, velocity: Velocity) -> Predict:
        return self.bind(self.prediction.start(velocity))

    def bind(self, predict: Predict) -> Predict:
        """The step around a started prediction. Transitions that take turns
        in one trajectory share its prediction, and so its history."""

        async def step(point: Row) -> Tensor:
            if (kappa := self.kappa(point)) is not None:
                point = point | {"kappa": kappa}
            v = await predict(point)
            if not self.stochastic(point):
                return self.deterministic(point, v)
            dist = self.distribution(point, v)
            sample = dist.mean + dist.scale * self.noise(point)
            if (replay := point.get("replay")) is not None:
                replay.steps.append(
                    point.pick(*STEP_KEYS)
                    | {
                        "next_latents": sample,
                        "log_prob": self.log_prob(dist, sample),
                        "transition": self,
                    }
                )
            return sample

        return step
