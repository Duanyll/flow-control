"""The leaf every prediction tree ends in."""

from functools import partial
from typing import Literal

from ..base import BasePrediction, Predict, Velocity, prediction_registry


@prediction_registry.register("model")
class ModelPrediction(BasePrediction):
    type: Literal["model"] = "model"
    variant: str | None = None

    def start(self, velocity: Velocity) -> Predict:
        if self.variant is None:
            return velocity
        return partial(velocity, variant=self.variant)
