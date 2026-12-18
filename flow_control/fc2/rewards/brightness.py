"""A simple image reward for exercising the full rollout path."""

from typing import Literal

from torch import Tensor

from flow_control.fc2.runtime import actor_registry, op, rpc

from .base import ImageReward


@actor_registry.register("brightness")
class BrightnessReward(ImageReward):
    type: Literal["brightness"] = "brightness"

    @rpc
    async def score(self, image: Tensor) -> Tensor:
        return await self._score(image)

    @op
    def _score(self, image: Tensor) -> Tensor:
        return image.float().mean()
