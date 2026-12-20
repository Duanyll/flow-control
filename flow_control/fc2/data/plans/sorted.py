"""The fixed cost order of validation and inference."""

from typing import Literal

from ..readers import Reader
from .base import BasePlan, plan_registry


@plan_registry.register("sorted")
class SortedPlan(BasePlan):
    """Every row by `(cost, sig)`, the same in every epoch. Adjacent rows,
    which the entry gives to different ranks, cost about the same."""

    type: Literal["sorted"] = "sorted"

    def order(self, reader: Reader, *, seed: int, epoch: int) -> list[int]:
        entries = self.entries(reader)
        return sorted(range(len(entries)), key=lambda i: entries[i].order)
