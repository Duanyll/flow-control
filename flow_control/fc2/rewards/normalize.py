"""Element-wise transforms from a scorer's native range to the one it trains in."""

from abc import ABC, abstractmethod
from typing import Annotated, Literal

import torch
from pydantic import SerializeAsAny
from torch import Tensor

from flow_control.fc2.runtime import Config
from flow_control.utils.registry import Registry, RegistryUnion


class BaseNormalize(Config, ABC):
    @abstractmethod
    def apply(self, x: Tensor) -> Tensor:
        """Transform raw scores of any shape."""


normalize_registry = Registry("fc2.normalize", base=BaseNormalize)
Normalize = SerializeAsAny[
    Annotated[BaseNormalize, RegistryUnion(normalize_registry, "type")]
]


@normalize_registry.register("identity")
class IdentityNormalize(BaseNormalize):
    type: Literal["identity"] = "identity"

    def apply(self, x: Tensor) -> Tensor:
        return x


@normalize_registry.register("affine")
class AffineNormalize(BaseNormalize):
    """`x * scale + offset`, such as CLIP logits over 30."""

    type: Literal["affine"] = "affine"
    scale: float = 1.0
    offset: float = 0.0

    def apply(self, x: Tensor) -> Tensor:
        return x * self.scale + self.offset


@normalize_registry.register("sigmoid")
class SigmoidNormalize(BaseNormalize):
    """`sigmoid((x - offset) * scale)` for an unbounded score."""

    type: Literal["sigmoid"] = "sigmoid"
    scale: float = 1.0
    offset: float = 0.0

    def apply(self, x: Tensor) -> Tensor:
        return torch.sigmoid((x - self.offset) * self.scale)


@normalize_registry.register("clamp")
class ClampNormalize(BaseNormalize):
    type: Literal["clamp"] = "clamp"
    low: float = 0.0
    high: float = 1.0

    def apply(self, x: Tensor) -> Tensor:
        return x.clamp(self.low, self.high)
