"""A simple image reward for exercising the full rollout path."""

from typing import Literal

from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry

from ..base import RewardModel


@actor_registry.register("brightness")
class BrightnessReward(RewardModel):
    type: Literal["brightness"] = "brightness"

    def score_batch(self, rows: list[Row]) -> list[Tensor]:
        return [row["clean_image"].float().mean().reshape(1) for row in rows]
