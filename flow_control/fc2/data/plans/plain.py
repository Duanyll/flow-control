"""An order that knows no cost."""

from typing import Literal

import torch

from ..readers import Reader
from .base import BasePlan, generator, plan_registry


@plan_registry.register("plain")
class PlainPlan(BasePlan):
    """Every row once, in a seeded permutation or in source order."""

    type: Literal["plain"] = "plain"
    shuffle: bool = True

    def order(self, reader: Reader, *, seed: int, epoch: int) -> list[int]:
        if not self.shuffle:
            return list(range(len(reader)))
        return torch.randperm(len(reader), generator=generator(seed, epoch)).tolist()
