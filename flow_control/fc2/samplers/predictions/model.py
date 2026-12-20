"""The leaf every prediction tree ends in."""

from functools import partial
from typing import Literal

from torch import Tensor

from flow_control.fc2.runtime import Row

from ..base import BasePrediction, Predict, Velocity, prediction_registry


@prediction_registry.register("model")
class ModelPrediction(BasePrediction):
    type: Literal["model"] = "model"
    variant: str | None = None

    @property
    def extra_inputs(self) -> set[str]:
        # Read only to refuse it: a tiled row sampled without a `tiled` node
        # must fail here rather than lose its layout in `Sampling.project`.
        return {"tiling"}

    def start(self, velocity: Velocity) -> Predict:
        call = (
            velocity
            if self.variant is None
            else partial(velocity, variant=self.variant)
        )

        async def predict(row: Row) -> Tensor:
            if "tiling" in row:
                raise ValueError(
                    "The row carries a tile layout but no `tiled` prediction wraps "
                    'this model prediction. Tiling is opt-in: add {"type": "tiled"} '
                    "around the model."
                )
            return await call(row)

        return predict
