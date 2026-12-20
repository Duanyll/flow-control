"""Optimizers a trainable actor builds over its parameters. The fields of a
member other than `type` are the keyword arguments of its class."""

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Annotated, Any, ClassVar, Literal

import torch
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt, SerializeAsAny
from torch import nn
from torch.distributed.tensor import DTensor

from flow_control.fc2.runtime import Config
from flow_control.utils.registry import Registry, RegistryUnion

Beta = Annotated[float, Field(ge=0.0, lt=1.0)]


class BaseOptimizer(Config, ABC):
    lr: PositiveFloat = 1e-4
    weight_decay: NonNegativeFloat = 0.0

    @abstractmethod
    def build(self, parameters: list[nn.Parameter]) -> torch.optim.Optimizer:
        """One parameter group over `parameters`."""

    def options(self) -> dict[str, Any]:
        return self.model_dump(exclude={"type"})

    def loaded(self, optimizer: torch.optim.Optimizer) -> None:
        """Called after every `load_state_dict` of `optimizer`, before its next step."""


def _split(parameters: list[nn.Parameter]) -> bool:
    """Whether a rank holds only part of some parameter: a shard group of
    several ranks. Replicas of one rank hold whole parameters."""
    return any(
        isinstance(p, DTensor)
        and any(
            placement.is_shard() and p.device_mesh.size(dim) > 1
            for dim, placement in enumerate(p.placements)
        )
        for p in parameters
    )


optimizer_registry = Registry("fc2.optimizer", base=BaseOptimizer)
Optimizer = SerializeAsAny[
    Annotated[BaseOptimizer, RegistryUnion(optimizer_registry, "type")]
]


@optimizer_registry.register("adamw")
class AdamW(BaseOptimizer):
    type: Literal["adamw"] = "adamw"
    weight_decay: NonNegativeFloat = 0.01
    betas: tuple[Beta, Beta] = (0.9, 0.999)
    eps: PositiveFloat = 1e-8
    amsgrad: bool = False

    def build(self, parameters: list[nn.Parameter]) -> torch.optim.Optimizer:
        return torch.optim.AdamW(parameters, **self.options())


@optimizer_registry.register("adam")
class Adam(BaseOptimizer):
    type: Literal["adam"] = "adam"
    betas: tuple[Beta, Beta] = (0.9, 0.999)
    eps: PositiveFloat = 1e-8
    amsgrad: bool = False

    def build(self, parameters: list[nn.Parameter]) -> torch.optim.Optimizer:
        return torch.optim.Adam(parameters, **self.options())


@optimizer_registry.register("sgd")
class SGD(BaseOptimizer):
    type: Literal["sgd"] = "sgd"
    momentum: NonNegativeFloat = 0.0
    dampening: float = 0.0
    nesterov: bool = False

    def build(self, parameters: list[nn.Parameter]) -> torch.optim.Optimizer:
        return torch.optim.SGD(parameters, **self.options())


@optimizer_registry.register("prodigy")
class Prodigy(BaseOptimizer):
    """`prodigyopt.Prodigy` estimates the step size; `lr` scales the estimate."""

    type: Literal["prodigy"] = "prodigy"
    lr: PositiveFloat = 1.0
    betas: tuple[Beta, Beta] = (0.9, 0.999)
    beta3: Beta | None = None
    eps: PositiveFloat = 1e-8
    decouple: bool = True
    use_bias_correction: bool = False
    safeguard_warmup: bool = False
    d0: PositiveFloat = 1e-6
    d_coef: PositiveFloat = 1.0
    growth_rate: PositiveFloat | None = None
    """None lets the estimate grow without bound."""
    slice_p: PositiveInt = 1

    def build(self, parameters: list[nn.Parameter]) -> torch.optim.Optimizer:
        from prodigyopt import Prodigy

        if _split(parameters):
            # `.item()` of a partial DTensor sum is this rank's part, and its
            # own `fsdp_in_use` reduction runs on the default group in CUDA
            # tensors and fails at a zero rate, as DCP's state probe steps.
            raise ValueError(
                "Prodigy estimates its step size from sums over all parameters, "
                "but on a shard group of several ranks each rank holds a part of "
                'them. Train the actor on one rank or on replicas ("shard": 1).'
            )
        options = self.options() | {"growth_rate": self.growth_rate or math.inf}
        return Prodigy(parameters, **options)


class _BitsAndBytes(BaseOptimizer):
    """bitsandbytes keeps the state of a parameter of at least `min_8bit_size`
    elements in 8 bits, and a paged optimizer the state of a parameter of at
    least 1e5 elements in managed memory. That memory is never freed, so state
    that was parked or restored comes back as ordinary device tensors."""

    classes: ClassVar[Mapping[str, str]]
    """Tag to class name in `bitsandbytes.optim`."""
    type: str
    min_8bit_size: PositiveInt = 4096

    def build(self, parameters: list[nn.Parameter]) -> torch.optim.Optimizer:
        import bitsandbytes

        if any(isinstance(p, DTensor) for p in parameters):
            raise ValueError(
                f"The bitsandbytes optimizer {self.type!r} cannot step the "
                "parameters of an actor on a mesh: its kernels take plain tensors "
                "and have no DTensor rules. Train the actor without a mesh."
            )
        optimizer = getattr(bitsandbytes.optim, self.classes[self.type])
        return optimizer(parameters, **self.options())

    def loaded(self, optimizer: torch.optim.Optimizer) -> None:
        # Its `load_state_dict` leaves the moments where the snapshot kept them,
        # such as on the host after parking. A copy keeps no paged attribute.
        for parameter, state in optimizer.state.items():
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and value.device != parameter.device:
                    state[key] = value.to(parameter.device)


@optimizer_registry.register("adamw8bit")
@optimizer_registry.register("paged_adamw")
@optimizer_registry.register("paged_adamw8bit")
@optimizer_registry.register("paged_adamw32bit")
class BnbAdamW(_BitsAndBytes):
    classes = {
        "adamw8bit": "AdamW8bit",
        "paged_adamw": "PagedAdamW",
        "paged_adamw8bit": "PagedAdamW8bit",
        "paged_adamw32bit": "PagedAdamW32bit",
    }
    type: Literal["adamw8bit", "paged_adamw", "paged_adamw8bit", "paged_adamw32bit"] = (
        "adamw8bit"
    )
    weight_decay: NonNegativeFloat = 0.01
    betas: tuple[Beta, Beta] = (0.9, 0.999)
    eps: PositiveFloat = 1e-8


@optimizer_registry.register("adam8bit")
@optimizer_registry.register("paged_adam")
@optimizer_registry.register("paged_adam8bit")
@optimizer_registry.register("paged_adam32bit")
class BnbAdam(_BitsAndBytes):
    classes = {
        "adam8bit": "Adam8bit",
        "paged_adam": "PagedAdam",
        "paged_adam8bit": "PagedAdam8bit",
        "paged_adam32bit": "PagedAdam32bit",
    }
    type: Literal["adam8bit", "paged_adam", "paged_adam8bit", "paged_adam32bit"] = (
        "adam8bit"
    )
    betas: tuple[Beta, Beta] = (0.9, 0.999)
    eps: PositiveFloat = 1e-8


@optimizer_registry.register("lion8bit")
@optimizer_registry.register("paged_lion")
@optimizer_registry.register("paged_lion8bit")
class BnbLion(_BitsAndBytes):
    classes = {
        "lion8bit": "Lion8bit",
        "paged_lion": "PagedLion",
        "paged_lion8bit": "PagedLion8bit",
    }
    type: Literal["lion8bit", "paged_lion", "paged_lion8bit"] = "lion8bit"
    betas: tuple[Beta, Beta] = (0.9, 0.99)


if __name__ == "__main__":
    from pydantic import TypeAdapter
    from rich import print

    parse = TypeAdapter(Optimizer).validate_python
    parameter = nn.Parameter(torch.zeros(3))
    for spec in (
        {
            "type": "adamw",
            "lr": 3e-4,
            "betas": [0.8, 0.95],
            "eps": 1e-6,
            "amsgrad": True,
        },
        {"type": "adam", "weight_decay": 0.1},
        {"type": "sgd", "momentum": 0.9, "nesterov": True},
        {"type": "prodigy", "d_coef": 2.0, "growth_rate": 1.5},
        {"type": "paged_adamw8bit", "betas": [0.9, 0.99], "min_8bit_size": 16},
        {"type": "adam8bit"},
        {"type": "paged_lion"},
    ):
        config = parse(spec)
        assert parse(config.model_dump(mode="json")) == config
        optimizer = config.build([parameter])
        group = optimizer.param_groups[0]
        expected = config.options()
        if isinstance(config, _BitsAndBytes):
            assert type(optimizer).__name__ == config.classes[config.type]
            expected.pop("min_8bit_size")
        if isinstance(config, Prodigy):
            expected["growth_rate"] = 1.5
        assert all(group[key] == value for key, value in expected.items()), group
    assert (
        parse("prodigy").build([parameter]).param_groups[0]["growth_rate"] == math.inf
    )
    for bad in ({"type": "adamw", "betas": [0.9, 1.0]}, {"type": "lion"}):
        try:
            parse(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} must not validate")
    print("[green]optimizers: fields reach every class's parameter group[/green]")
