"""Classifier-free guidance between a conditional and a negative branch."""

import asyncio
from typing import Literal

from torch import Tensor

from flow_control.fc2.runtime import Row

from ..base import BasePrediction, Predict, Prediction, Velocity, prediction_registry
from .model import ModelPrediction


@prediction_registry.register("cfg")
class CfgPrediction(BasePrediction):
    type: Literal["cfg"] = "cfg"
    scale: float = 1.0
    prediction: Prediction = ModelPrediction()
    negative: Prediction | None = None
    negative_condition: Literal["negative", "positive"] = "negative"

    @property
    def extra_inputs(self) -> set[str]:
        if self.scale == 1:
            return self.prediction.extra_inputs
        fields = super().extra_inputs
        if self.negative_condition == "negative":
            fields.add("negative")
        return fields

    def start(self, velocity: Velocity) -> Predict:
        pos = self.prediction.start(velocity)
        if self.scale == 1:
            return pos
        neg = (self.negative or self.prediction).start(velocity)

        async def predict(row: Row) -> Tensor:
            other = row
            if self.negative_condition == "negative":
                if "negative" not in row:
                    raise ValueError(
                        "CFG needs negative conditions. Enable save_negative on the processor."
                    )
                other = row.without("negative") | row["negative"]
            async with asyncio.TaskGroup() as tasks:
                a = tasks.create_task(pos(row))
                b = tasks.create_task(neg(other))
            return b.result() + self.scale * (a.result() - b.result())

        return predict
