"""Choose the plan from what the source records about its rows."""

from typing import Literal

from pydantic import PositiveInt

from ..readers import Reader
from .base import BasePlan, plan_registry
from .plain import PlainPlan


@plan_registry.register("auto")
class AutoPlan(BasePlan):
    """The plan a consumer gets without naming one."""

    type: Literal["auto"] = "auto"
    shuffle: bool = True
    """False visits the rows in a fixed order, for validation and inference."""
    group_size: PositiveInt = 16
    """Adjacent rows of similar cost, for plans that sort by cost."""
    megabatch_groups: PositiveInt = 64
    """Groups sorted together on a random cache."""
    shuffle_mode: Literal["auto", "strict", "shard"] = "auto"
    """On a packed cache, `strict` permutes rows across shards at the price of
    random seeks. `auto` and `shard` read one shard after another."""

    def select(self, reader: Reader) -> BasePlan:
        return PlainPlan(shuffle=self.shuffle)

    def order(self, reader: Reader, *, seed: int, epoch: int) -> list[int]:
        return self.select(reader).order(reader, seed=seed, epoch=epoch)
