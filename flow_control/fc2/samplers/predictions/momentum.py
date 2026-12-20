"""Extrapolate a velocity along its change since the previous call."""

from typing import Literal

from pydantic import Field
from torch import Tensor

from flow_control.fc2.runtime import Row

from ..base import BasePrediction, Predict, Prediction, Velocity, prediction_registry
from .model import ModelPrediction


@prediction_registry.register("momentum")
class MomentumPrediction(BasePrediction):
    type: Literal["momentum"] = "momentum"
    prediction: Prediction = ModelPrediction()
    alpha: float
    beta: float = Field(ge=0, le=1)

    def start(self, velocity: Velocity) -> Predict:
        child = self.prediction.start(velocity)
        previous: Tensor | None = None

        async def predict(row: Row) -> Tensor:
            nonlocal previous
            v = await child(row)
            old = v if previous is None else previous
            previous = (1 - self.beta) * v + self.beta * old
            return v + self.alpha * (v - old)

        return predict
