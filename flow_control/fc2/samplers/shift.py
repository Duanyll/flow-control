"""Sigma grids for complete denoising trajectories."""

import math
from abc import ABC, abstractmethod
from typing import Annotated, Literal

import torch
from pydantic import SerializeAsAny
from torch import Tensor

from flow_control.fc2.runtime import Config, Row
from flow_control.utils.registry import Registry, RegistryUnion


class BaseShift(Config, ABC):
    image_seq_len_from: Literal["actual", "image_size"] = "actual"
    shift_terminal: float | None = None
    diffusers_grid: int | None = None

    def sigmas(self, row: Row, steps: int) -> list[float]:
        """Keep the scalar schedule on CPU and pin both endpoints exactly."""
        if steps == 1:
            return [1.0, 0.0]
        u = torch.linspace(1.0, 0.0, steps + 1, device="cpu")
        return [1.0, *self.transform(row, u)[1:-1].tolist(), 0.0]

    @abstractmethod
    def transform(self, row: Row, u: Tensor) -> Tensor:
        """Map a descending unit grid to noise levels for this row."""


shift_registry = Registry("fc2.shift", base=BaseShift)
Shift = SerializeAsAny[
    Annotated[
        BaseShift,
        RegistryUnion(shift_registry, "type", number_as=("constant", "shift_value")),
    ]
]


class FactorShift(BaseShift):
    """Shift the odds of each noise level by a common factor."""

    @abstractmethod
    def factor(self, seq_len: int, steps: int) -> float: ...

    def transform(self, row: Row, u: Tensor) -> Tensor:
        steps = len(u) - 1
        h, w = row["image_size"]
        # A tiled model sees only a fraction of the latent sequence.
        height, width = row.get("model_image_size", (h, w))
        if self.image_seq_len_from == "actual":
            seq_len = row["noisy_latents"].shape[1] * height * width // (h * w)
        else:
            seq_len = height * width // 256
        s = self.factor(seq_len, steps)

        def shift(t: Tensor) -> Tensor:
            return s * t / (1 + (s - 1) * t)

        if self.diffusers_grid:
            # The last positive point is shifted twice by set_timesteps.
            end = float(shift(u.new_tensor(1 / self.diffusers_grid)))
            inner = end + (1 - end) * (u * steps - 1) / (steps - 1)
            return torch.where(u * steps >= 1, shift(inner), 0)
        sigma = shift(u)
        if self.shift_terminal:
            scale = (1 - sigma[-2]) / (1 - self.shift_terminal)
            sigma = torch.where(sigma > 0, 1 - (1 - sigma) / scale, sigma)
        return sigma


@shift_registry.register("constant")
class ConstantShift(FactorShift):
    type: Literal["constant"] = "constant"
    shift_value: float = 1.0

    def factor(self, seq_len: int, steps: int) -> float:
        return self.shift_value


@shift_registry.register("linear")
class LinearShift(FactorShift):
    type: Literal["linear"] = "linear"
    base_image_seq_len: int = 256
    max_image_seq_len: int = 4096
    base_shift: float = 0.5
    max_shift: float = 1.15

    def factor(self, seq_len: int, steps: int) -> float:
        slope = (self.max_shift - self.base_shift) / (
            self.max_image_seq_len - self.base_image_seq_len
        )
        intercept = self.base_shift - slope * self.base_image_seq_len
        return math.exp(seq_len * slope + intercept)


@shift_registry.register("squared")
class SquaredShift(FactorShift):
    type: Literal["squared"] = "squared"
    base_image_seq_len: int = 256

    def factor(self, seq_len: int, steps: int) -> float:
        return (seq_len / self.base_image_seq_len) ** 0.5


@shift_registry.register("flux2")
class Flux2Shift(FactorShift):
    """Interpolate FLUX.2's empirical log shift between 10 and 200 steps."""

    type: Literal["flux2"] = "flux2"
    a1: float = 8.73809524e-05
    b1: float = 1.89833333
    a2: float = 0.00016927
    b2: float = 0.45666666
    image_seq_len_threshold: int = 4300
    c: float = 190.0
    d: float = 200.0

    def factor(self, seq_len: int, steps: int) -> float:
        high = self.a2 * seq_len + self.b2
        if seq_len > self.image_seq_len_threshold:
            return math.exp(high)
        low = self.a1 * seq_len + self.b1
        slope = (high - low) / self.c
        return math.exp(slope * steps + high - self.d * slope)


@shift_registry.register("logit_normal")
class LogitNormalShift(BaseShift):
    """Resolution-adjusted logit-normal quantiles, independent of factor options."""

    type: Literal["logit_normal"] = "logit_normal"
    mean: float = 0.0
    std: float = 1.5
    base_pixels: int = 512 * 512

    def transform(self, row: Row, u: Tensor) -> Tensor:
        h, w = row.get("model_image_size", row["image_size"])
        mean = self.mean + 0.5 * math.log(h * w / self.base_pixels)
        z = torch.special.ndtri(u.double())
        return torch.special.expit(mean + self.std * z).to(u.dtype)
