"""Composable sampling programs. Only the injected model leaf submits an op."""

import asyncio
from collections.abc import Callable, Coroutine
from typing import Annotated, Any, Literal

import torch
from pydantic import Field, PositiveInt, SerializeAsAny
from torch import Tensor

from flow_control.fc2.runtime import Config, Row
from flow_control.samplers.shift import ConstantShift, Shift
from flow_control.utils.registry import Registry, RegistryUnion

type Predict = Callable[[Row], Coroutine[Any, Any, Tensor]]


class Program(Config):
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

    def start(self, velocity: Predict) -> Predict:
        raise NotImplementedError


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
class Model(BasePrediction):
    type: Literal["model"] = "model"

    def start(self, velocity: Predict) -> Predict:
        return velocity


@prediction_registry.register("cfg")
class Cfg(BasePrediction):
    type: Literal["cfg"] = "cfg"
    scale: float = 1.0
    prediction: Prediction = Model()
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

    def start(self, velocity: Predict) -> Predict:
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
class Momentum(BasePrediction):
    type: Literal["momentum"] = "momentum"
    prediction: Prediction = Model()
    alpha: float
    beta: float = Field(ge=0, le=1)

    def start(self, velocity: Predict) -> Predict:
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
class Euler(BaseTransition):
    type: Literal["euler"] = "euler"
    prediction: Prediction = Model()

    def start(self, velocity: Predict) -> Predict:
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
class Grid(BaseSampler):
    type: Literal["grid"] = "grid"
    steps: PositiveInt = 20
    shift: Shift = ConstantShift()
    transition: Transition = Euler()

    @property
    def extra_inputs(self) -> set[str]:
        return super().extra_inputs | {"model_image_size"}

    def start(self, velocity: Predict) -> Predict:
        step = self.transition.start(velocity)

        async def sample(row: Row) -> Tensor:
            curve = self.shift.curve(dict(row), self.steps)
            u = torch.linspace(
                curve.inverse(1.0), curve.inverse(0.0), self.steps + 1, device="cpu"
            )
            sigmas = [1.0, *curve(u)[1:-1].tolist(), 0.0]
            x = row["noisy_latents"]
            for sigma, end in zip(sigmas[:-1], sigmas[1:], strict=True):
                x = await step(
                    row | {"noisy_latents": x, "sigma": sigma, "sigma_next": end}
                )
            return x

        return sample
