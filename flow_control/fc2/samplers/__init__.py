"""Composable sampling programs. Only the injected model leaf submits an op."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable, Coroutine
from functools import partial
from itertools import pairwise
from typing import Annotated, Any, Literal, Protocol

from pydantic import Field, PositiveInt, SerializeAsAny
from torch import Tensor

from flow_control.fc2.runtime import Config, Row
from flow_control.utils.registry import Registry, RegistryUnion

from .shift import ConstantShift, Shift

type Predict = Callable[[Row], Coroutine[Any, Any, Tensor]]


class Velocity(Protocol):
    """The caller supplies a default variant. Individual leaves can override it."""

    async def __call__(self, row: Row, /, *, variant: str = ...) -> Tensor: ...


class Program(Config, ABC):
    """One closure per trajectory (or branch). Configs are reusable across requests."""

    @property
    def extra_inputs(self) -> set[str]:
        """Additional external row keys needed at the sampler boundary."""
        keys: set[str] = set()
        for field in type(self).model_fields:
            child = getattr(self, field)
            if isinstance(child, Program):
                keys.update(child.extra_inputs)
        return keys

    @abstractmethod
    def start(self, velocity: Velocity) -> Predict:
        """Bind a model call and create fresh state for this trajectory."""


class BasePrediction(Program):
    """Read a point and return its velocity."""


prediction_registry = Registry("fc2.prediction", base=BasePrediction)
Prediction = SerializeAsAny[
    Annotated[
        BasePrediction,
        RegistryUnion(prediction_registry, "type", number_as=("cfg", "scale")),
    ]
]


@prediction_registry.register("model")
class ModelPrediction(BasePrediction):
    type: Literal["model"] = "model"
    variant: str | None = None

    def start(self, velocity: Velocity) -> Predict:
        if self.variant is None:
            return velocity
        return partial(velocity, variant=self.variant)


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


class BaseTransition(Program):
    """Read sigma and sigma_next from a point and return the next latent."""


transition_registry = Registry("fc2.transition", base=BaseTransition)
Transition = SerializeAsAny[
    Annotated[BaseTransition, RegistryUnion(transition_registry, "type")]
]


@transition_registry.register("euler")
class EulerTransition(BaseTransition):
    type: Literal["euler"] = "euler"
    prediction: Prediction = ModelPrediction()

    def start(self, velocity: Velocity) -> Predict:
        predict = self.prediction.start(velocity)

        async def step(row: Row) -> Tensor:
            x = row["noisy_latents"]
            return x + await predict(row) * (
                x.new_full((), row["sigma_next"]) - x.new_full((), row["sigma"])
            )

        return step


class BaseSampler(Program):
    """Advance a trajectory from its initial noise to a final latent."""


sampler_registry = Registry("fc2.sampler", base=BaseSampler)
Sampler = SerializeAsAny[
    Annotated[BaseSampler, RegistryUnion(sampler_registry, "type")]
]


@sampler_registry.register("grid")
class GridSampler(BaseSampler):
    type: Literal["grid"] = "grid"
    steps: PositiveInt = 20
    shift: Shift = ConstantShift()
    transition: Transition = EulerTransition()

    @property
    def extra_inputs(self) -> set[str]:
        return super().extra_inputs | {"model_image_size"}

    def start(self, velocity: Velocity) -> Predict:
        step = self.transition.start(velocity)

        async def sample(row: Row) -> Tensor:
            return await self.integrate(row, step)

        return sample

    async def integrate(self, row: Row, step: Predict) -> Tensor:
        x = row["noisy_latents"]
        for sigma, end in pairwise(self.shift.sigmas(row, self.steps)):
            x = await step(
                row | {"noisy_latents": x, "sigma": sigma, "sigma_next": end}
            )
        return x
