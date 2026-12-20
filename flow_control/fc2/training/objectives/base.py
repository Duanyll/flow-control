"""What an endpoint objective declares and computes."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Annotated

from pydantic import SerializeAsAny
from torch import Tensor

from flow_control.fc2.runtime import Config, Row
from flow_control.utils.registry import Registry, RegistryUnion

from ..update import LossOutput


class BaseObjective(Config, ABC):
    @abstractmethod
    def rollout_variant(self) -> str:
        """The variant that samples the endpoints unless a program names another."""

    @abstractmethod
    def required_variants(self) -> tuple[str, ...]:
        """Auxiliary variants whose no-grad velocities `compute` reads."""

    @abstractmethod
    def compute(
        self, point: Row, current: Tensor, aux: Mapping[str, Tensor]
    ) -> LossOutput:
        """The loss of one point and its detached metrics.

        `point` holds fp32 `clean_latents`, `noise` and `noisy_latents`, the
        float `sigma` and `advantage`, and `state`, what the dynamics carries
        between prompt batches. `current` has a graph. `aux` maps each
        required variant to its velocity at the same point.
        """


objective_registry = Registry("fc2.objective", base=BaseObjective)
Objective = SerializeAsAny[
    Annotated[BaseObjective, RegistryUnion(objective_registry, "type")]
]
