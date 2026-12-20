"""Where each rollout endpoint is re-noised for training."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Annotated, Literal

import torch
from pydantic import PositiveInt, SerializeAsAny

from flow_control.fc2.runtime import Config
from flow_control.utils.registry import Registry, RegistryUnion

from .timestep import LogitNormalTimestepWeighting, TimestepWeighting


class BaseTrainTimesteps(Config, ABC):
    @abstractmethod
    def draw(self, sigmas: Sequence[float], generator: torch.Generator) -> list[float]:
        """Training sigmas for one rollout whose samplers executed `sigmas`,
        terminal included. Every rollout of a batch with the same grid length
        gets the same number."""


train_timesteps_registry = Registry("fc2.train_timesteps", base=BaseTrainTimesteps)
TrainTimesteps = SerializeAsAny[
    Annotated[BaseTrainTimesteps, RegistryUnion(train_timesteps_registry, "type")]
]


@train_timesteps_registry.register("continuous")
class ContinuousTimesteps(BaseTrainTimesteps):
    """`count` draws from a timestep distribution, whatever grid was sampled."""

    type: Literal["continuous"] = "continuous"
    count: PositiveInt
    weighting: TimestepWeighting = LogitNormalTimestepWeighting()

    def draw(self, sigmas: Sequence[float], generator: torch.Generator) -> list[float]:
        return self.weighting.sample_timesteps(self.count, generator).tolist()
