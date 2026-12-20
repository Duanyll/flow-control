"""Weight a per-example loss by the noise level it was drawn at."""

import math
from abc import ABC, abstractmethod
from typing import Annotated, Literal

import torch
from pydantic import SerializeAsAny
from torch import Tensor

from flow_control.fc2.runtime import Config
from flow_control.utils.registry import Registry, RegistryUnion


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
