"""Learning-rate schedules, advanced once per optimizer step. The fields of a
torch member other than `type` are the keyword arguments of its class."""

from abc import ABC, abstractmethod
from typing import Annotated, ClassVar, Literal, Self

import torch
from pydantic import (
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    SerializeAsAny,
    model_validator,
)
from torch.optim import lr_scheduler
from torch.optim.lr_scheduler import LRScheduler

from flow_control.fc2.runtime import Config
from flow_control.utils.registry import Registry, RegistryUnion

Factor = Annotated[float, Field(ge=0.0, le=1.0)]


class BaseSchedule(Config, ABC):
    @abstractmethod
    def build(self, optimizer: torch.optim.Optimizer) -> LRScheduler:
        """Sets the rate of the first step on `optimizer`."""


schedule_registry = Registry("fc2.schedule", base=BaseSchedule)
Schedule = SerializeAsAny[
    Annotated[BaseSchedule, RegistryUnion(schedule_registry, "type")]
]


class _TorchSchedule(BaseSchedule):
    scheduler: ClassVar[type[LRScheduler]]

    def build(self, optimizer: torch.optim.Optimizer) -> LRScheduler:
        return self.scheduler(optimizer, **self.model_dump(exclude={"type"}))


@schedule_registry.register("constant")
class ConstantSchedule(_TorchSchedule):
    """`factor` times the rate for the first `total_iters` steps, then the rate."""

    scheduler = lr_scheduler.ConstantLR
    type: Literal["constant"] = "constant"
    factor: Factor = 1.0
    total_iters: NonNegativeInt = 5


@schedule_registry.register("linear")
class LinearSchedule(_TorchSchedule):
    scheduler = lr_scheduler.LinearLR
    type: Literal["linear"] = "linear"
    start_factor: Annotated[float, Field(gt=0.0, le=1.0)] = 1 / 3
    end_factor: Factor = 1.0
    total_iters: NonNegativeInt = 5


@schedule_registry.register("exponential")
class ExponentialSchedule(_TorchSchedule):
    scheduler = lr_scheduler.ExponentialLR
    type: Literal["exponential"] = "exponential"
    gamma: PositiveFloat


@schedule_registry.register("step")
class StepSchedule(_TorchSchedule):
    scheduler = lr_scheduler.StepLR
    type: Literal["step"] = "step"
    step_size: PositiveInt
    gamma: PositiveFloat = 0.1


@schedule_registry.register("multi_step")
class MultiStepSchedule(_TorchSchedule):
    scheduler = lr_scheduler.MultiStepLR
    type: Literal["multi_step"] = "multi_step"
    milestones: tuple[PositiveInt, ...]
    gamma: PositiveFloat = 0.1


@schedule_registry.register("cosine_annealing")
class CosineAnnealingSchedule(_TorchSchedule):
    scheduler = lr_scheduler.CosineAnnealingLR
    type: Literal["cosine_annealing"] = "cosine_annealing"
    T_max: PositiveInt
    eta_min: NonNegativeFloat = 0.0


@schedule_registry.register("cosine_annealing_warm_restarts")
class CosineAnnealingWarmRestartsSchedule(_TorchSchedule):
    scheduler = lr_scheduler.CosineAnnealingWarmRestarts
    type: Literal["cosine_annealing_warm_restarts"] = "cosine_annealing_warm_restarts"
    T_0: PositiveInt
    T_mult: PositiveInt = 1
    eta_min: NonNegativeFloat = 0.0


@schedule_registry.register("polynomial")
class PolynomialSchedule(_TorchSchedule):
    scheduler = lr_scheduler.PolynomialLR
    type: Literal["polynomial"] = "polynomial"
    total_iters: NonNegativeInt = 5
    power: float = 1.0


@schedule_registry.register("one_cycle")
class OneCycleSchedule(_TorchSchedule):
    """Replaces the optimizer's rate, and with `cycle_momentum` its momentum or
    first beta."""

    scheduler = lr_scheduler.OneCycleLR
    type: Literal["one_cycle"] = "one_cycle"
    max_lr: PositiveFloat
    total_steps: PositiveInt
    pct_start: Annotated[float, Field(gt=0.0, lt=1.0)] = 0.3
    anneal_strategy: Literal["cos", "linear"] = "cos"
    cycle_momentum: bool = True
    base_momentum: NonNegativeFloat = 0.85
    max_momentum: NonNegativeFloat = 0.95
    div_factor: PositiveFloat = 25.0
    final_div_factor: PositiveFloat = 1e4
    three_phase: bool = False


@schedule_registry.register("diffusers")
class DiffusersSchedule(BaseSchedule):
    """`diffusers.optimization.get_scheduler(name, ...)`."""

    type: Literal["diffusers"] = "diffusers"
    name: Literal[
        "linear",
        "cosine",
        "cosine_with_restarts",
        "polynomial",
        "constant",
        "constant_with_warmup",
        "piecewise_constant",
    ]
    num_warmup_steps: NonNegativeInt | None = None
    num_training_steps: PositiveInt | None = None
    num_cycles: PositiveInt = 1
    """Restarts of `cosine_with_restarts`."""
    power: float = 1.0
    """Of `polynomial`."""
    step_rules: str | None = None
    """Of `piecewise_constant`, such as `"1:10,0.1:20,0.01"`."""

    @model_validator(mode="after")
    def _check_steps(self) -> Self:
        required = {
            "constant": (),
            "piecewise_constant": (),
            "constant_with_warmup": ("num_warmup_steps",),
        }.get(self.name, ("num_warmup_steps", "num_training_steps"))
        for field in required:
            if getattr(self, field) is None:
                raise ValueError(f"The diffusers schedule {self.name!r} needs {field}")
        return self

    def build(self, optimizer: torch.optim.Optimizer) -> LRScheduler:
        from diffusers.optimization import get_scheduler

        return get_scheduler(optimizer=optimizer, **self.model_dump(exclude={"type"}))


if __name__ == "__main__":
    from pydantic import TypeAdapter
    from rich import print

    parse = TypeAdapter(Schedule).validate_python

    def rates(schedule: BaseSchedule, steps: int, state: dict | None = None):
        parameter = torch.nn.Parameter(torch.ones(2))
        optimizer = torch.optim.SGD([parameter], lr=0.5, momentum=0.9)
        scheduler = schedule.build(optimizer)
        if state is not None:
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
        seen = []
        for _ in range(steps):
            seen.append(scheduler.get_last_lr()[0])
            parameter.grad = torch.ones(2)
            optimizer.step()
            scheduler.step()
        saved = {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }
        return seen, saved

    # Every member resumes the rates it would have applied without a restart.
    for spec in (
        "constant",
        {"type": "constant", "factor": 0.5, "total_iters": 2},
        "linear",
        {"type": "exponential", "gamma": 0.8},
        {"type": "step", "step_size": 2},
        {"type": "multi_step", "milestones": [1, 3]},
        {"type": "cosine_annealing", "T_max": 5, "eta_min": 0.01},
        {"type": "cosine_annealing_warm_restarts", "T_0": 2, "T_mult": 2},
        "polynomial",
        {"type": "one_cycle", "max_lr": 1.0, "total_steps": 7},
        {
            "type": "diffusers",
            "name": "cosine",
            "num_warmup_steps": 2,
            "num_training_steps": 6,
        },
        {
            "type": "diffusers",
            "name": "piecewise_constant",
            "step_rules": "1:2,0.1:4,0.01",
        },
    ):
        schedule = parse(spec)
        assert parse(schedule.model_dump(mode="json")) == schedule
        whole, _ = rates(schedule, 7)
        head, state = rates(schedule, 3)
        tail, _ = rates(schedule, 4, state)
        assert head + tail == whole, (spec, whole, head + tail)
        assert len(set(whole)) > 1 or spec == "constant", (spec, whole)
    for bad in (
        {"type": "diffusers", "name": "cosine", "num_warmup_steps": 2},
        {"type": "constant", "factor": 2.0},
    ):
        try:
            parse(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} must not validate")
    print("[green]schedules: every member resumes its rates[/green]")
