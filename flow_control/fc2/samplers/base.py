"""Contracts of the three sampling families and the rows they exchange.

A prediction reads a point and returns its velocity. A transition reads a step
and returns the next latents. A sampler advances a row to its final point.
Only the injected model leaf submits an op.

Row keys:

- point: `noisy_latents` as `[1, N, D]` fp32, `sigma` as a float, `image_size`
  and the model's conditions.
- step: the point plus `sigma_next`, and `step_index` and `step_count` of the
  enclosing grid.
- `kappa`: added by a transition for its own prediction. CFG++ scales its
  guidance by it to keep the mean of that step.
- call: `generator`, one `torch.Generator` for all noise of the call. `replay`,
  a `Replay` the caller wants filled. `trajectory`, the model's scratch space.
- state: what a sampler returns. The row at its final point, with `sigmas`, the
  executed grid of every grid that ran.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Coroutine
from typing import Annotated, Any, Protocol

import torch
from pydantic import BeforeValidator, SerializeAsAny
from torch import Tensor

from flow_control.fc2.runtime import Config, Row
from flow_control.utils.registry import Registry, RegistryUnion

type Predict = Callable[[Row], Coroutine[Any, Any, Tensor]]
type Advance = Callable[[Row], Coroutine[Any, Any, Row]]

STEP_KEYS = (
    "noisy_latents",
    "sigma",
    "sigma_next",
    "step_index",
    "step_count",
    "kappa",
)
"""What a recorded step keeps of its point: all a transition's likelihood reads."""


class Velocity(Protocol):
    """The caller supplies a default variant. Individual leaves can override it."""

    async def __call__(self, row: Row, /, *, variant: str = ...) -> Tensor: ...


class Replay:
    """The stochastic steps of one trajectory, for a caller that replays them.

    The caller puts one in the row as `replay`. A transition appends a row for
    each step it draws noise in: the `STEP_KEYS` of its point, `next_latents`,
    `log_prob` and itself as `transition`. It holds tensors and a config, so it
    stays on the rank that sampled.
    """

    __slots__ = ("steps",)

    def __init__(self) -> None:
        self.steps: list[Row] = []


def begin(row: Row) -> Row:
    """The row a trajectory starts from: pure noise unless the caller says
    otherwise, and one generator shared by every stochastic node of the call."""
    changes: dict[str, Any] = {}
    if "sigma" not in row:
        changes["sigma"] = 1.0
    if "generator" not in row and "sampling_seed" in row:
        device = row["noisy_latents"].device
        changes["generator"] = torch.Generator(device).manual_seed(row["sampling_seed"])
    return row | changes if changes else row


def randn(row: Row) -> Tensor:
    """Noise shaped like the row's latents, from the generator of its call."""
    generator = row.get("generator")
    if generator is None:
        raise ValueError(
            "A stochastic sampler needs sampling_seed in the row it starts from"
        )
    x = row["noisy_latents"]
    return torch.randn(
        x.shape, generator=generator, device=x.device, dtype=torch.float32
    )


class Program(Config):
    """One closure per trajectory (or branch). Configs are reusable across requests."""

    @property
    def extra_inputs(self) -> set[str]:
        """Additional external row keys needed at the sampler boundary."""
        keys: set[str] = set()
        for field in type(self).model_fields:
            value = getattr(self, field)
            for child in value if isinstance(value, (list, tuple)) else (value,):
                if isinstance(child, Program):
                    keys.update(child.extra_inputs)
        return keys


class BasePrediction(Program, ABC):
    """Read a point and return its velocity."""

    @abstractmethod
    def start(self, velocity: Velocity) -> Predict:
        """Bind a model call and create fresh state for this trajectory."""


class BaseTransition(Program, ABC):
    """Read a step and return the next latents."""

    @abstractmethod
    def start(self, velocity: Velocity) -> Predict:
        """Bind a model call and create fresh state for this trajectory."""


class BaseSampler(Program, ABC):
    """Advance a row from its sigma to where the trajectory ends."""

    @abstractmethod
    def start(self, velocity: Velocity) -> Advance:
        """Bind a model call and create fresh state for this trajectory. The
        returned call takes `begin(row)` or the state of an earlier sampler."""


def _guidance_shorthand(value: object) -> object:
    """A bare number is a guidance scale."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {"type": "cfg", "scale": value}
    return value


def _stages_shorthand(value: object) -> object:
    """A bare list is a sequence of stages."""
    if isinstance(value, list):
        return {"type": "sequential", "steps": value}
    return value


prediction_registry = Registry("fc2.prediction", base=BasePrediction)
_Prediction = SerializeAsAny[
    Annotated[BasePrediction, RegistryUnion(prediction_registry, "type")]
]
# The shorthand names `cfg` at validation, so a module that only declares a
# prediction field does not depend on that member.
Prediction = Annotated[
    _Prediction,
    BeforeValidator(_guidance_shorthand, json_schema_input_type=float | _Prediction),
]
transition_registry = Registry("fc2.transition", base=BaseTransition)
Transition = SerializeAsAny[
    Annotated[BaseTransition, RegistryUnion(transition_registry, "type")]
]
sampler_registry = Registry("fc2.sampler", base=BaseSampler)
_Sampler = SerializeAsAny[
    Annotated[BaseSampler, RegistryUnion(sampler_registry, "type")]
]
# Like the guidance number, the list names `sequential` only at validation.
Sampler = Annotated[
    _Sampler,
    BeforeValidator(
        _stages_shorthand, json_schema_input_type=list[_Sampler] | _Sampler
    ),
]
