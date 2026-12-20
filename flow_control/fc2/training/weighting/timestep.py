"""Distributions over the noise level of a training point."""

from abc import ABC, abstractmethod
from typing import Annotated, Literal

import torch
from pydantic import NonNegativeFloat, SerializeAsAny
from torch import Tensor

from flow_control.fc2.runtime import Config
from flow_control.utils.registry import Registry, RegistryUnion


class BaseTimestepWeighting(Config, ABC):
    @abstractmethod
    def sample_timesteps(self, count: int, generator: torch.Generator) -> Tensor:
        """`count` sigmas in `[0, 1]` on the host. The caller keys the CPU
        generator, so a draw depends on neither batching nor restarts."""


timestep_weighting_registry = Registry(
    "fc2.timestep_weighting", base=BaseTimestepWeighting
)
TimestepWeighting = SerializeAsAny[
    Annotated[BaseTimestepWeighting, RegistryUnion(timestep_weighting_registry, "type")]
]


@timestep_weighting_registry.register("logit_normal")
class LogitNormalTimestepWeighting(BaseTimestepWeighting):
    type: Literal["logit_normal"] = "logit_normal"
    mean: float = 0.0
    std: NonNegativeFloat = 1.0

    def sample_timesteps(self, count: int, generator: torch.Generator) -> Tensor:
        return torch.normal(
            self.mean, self.std, size=(count,), generator=generator
        ).sigmoid()
