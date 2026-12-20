"""An order that knows no cost."""

import random
from typing import Literal

from ..readers import Reader
from .base import BasePlan, plan_registry


@plan_registry.register("plain")
class PlainPlan(BasePlan):
    """Every row once, in a seeded permutation or in source order."""

    type: Literal["plain"] = "plain"
    shuffle: bool = True

    def order(self, reader: Reader, *, seed: int, epoch: int) -> list[int]:
        indices = list(range(len(reader)))
        if self.shuffle:
            random.Random(seed + epoch).shuffle(indices)
        return indices
