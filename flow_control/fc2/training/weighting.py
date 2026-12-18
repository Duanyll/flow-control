"""Sample noise levels and weight the corresponding per-example losses."""

import math
from abc import ABC, abstractmethod
from typing import Annotated, Literal

import torch
from pydantic import NonNegativeFloat, SerializeAsAny
from torch import Tensor

from flow_control.fc2.runtime import Config
from flow_control.utils.registry import Registry, RegistryUnion


class LogitNormalTimestep(Config):
    type: Literal["logit_normal"] = "logit_normal"
    mean: float = 0.0
    std: NonNegativeFloat = 1.0

    def sample(self, generator: torch.Generator) -> Tensor:
        return torch.normal(self.mean, self.std, size=(), generator=generator).sigmoid()


class BaseLossWeighting(Config, ABC):
    @abstractmethod
    def get_weights(self, sigma: Tensor) -> Tensor:
        """Return one multiplier for each sampled noise level."""


loss_weighting_registry = Registry("fc2.loss_weighting", base=BaseLossWeighting)
LossWeighting = SerializeAsAny[
    Annotated[BaseLossWeighting, RegistryUnion(loss_weighting_registry, "type")]
]


@loss_weighting_registry.register("uniform")
class UniformLossWeighting(BaseLossWeighting):
    type: Literal["uniform"] = "uniform"

    def get_weights(self, sigma: Tensor) -> Tensor:
        return torch.ones_like(sigma)


@loss_weighting_registry.register("sigma_squared")
class SigmaSquaredLossWeighting(BaseLossWeighting):
    type: Literal["sigma_squared"] = "sigma_squared"

    def get_weights(self, sigma: Tensor) -> Tensor:
        return sigma**-2.0


@loss_weighting_registry.register("cosmap")
class CosmapLossWeighting(BaseLossWeighting):
    type: Literal["cosmap"] = "cosmap"

    def get_weights(self, sigma: Tensor) -> Tensor:
        return 2 / (math.pi * (1 - 2 * sigma + 2 * sigma.square()))
