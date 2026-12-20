"""Sigma grids as invertible curves sigma = F(u) on [0, 1]."""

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
    """`actual` reads the token count off `noisy_latents`, `image_size`
    assumes 16x16 pixels per token."""
    shift_terminal: float | None = None
    """Stretch the last positive sigma of a grid that ends at 0 to this value."""
    diffusers_grid: int | None = None
    """diffusers' `set_timesteps` grid with this many training timesteps. Full
    1 -> 0 grids only."""

    def sigmas(
        self, row: Row, steps: int, start: float = 1.0, end: float = 0.0
    ) -> list[float]:
        """`steps + 1` noise levels from `start` to `end`, both exact.

        The grid is linear in u between the inverses of its endpoints, so a
        grid that starts or ends inside the schedule lies on the curve of the
        full 1 -> 0 grid. A step-dependent shift sees the step count of the full
        grid with the same spacing in sigma. The scalar schedule stays on CPU.
        """
        full = round(steps / abs(start - end))
        u = torch.linspace(
            self.inverse(row, start, full),
            self.inverse(row, end, full),
            steps + 1,
            device="cpu",
        )
        return [start, *self.transform(row, u, full)[1:-1].tolist(), end]

    @abstractmethod
    def transform(self, row: Row, u: Tensor, steps: int) -> Tensor:
        """Sigma = F(u) over a whole grid, endpoints included. `steps` counts
        the full 1 -> 0 grid."""

    @abstractmethod
    def inverse(self, row: Row, sigma: float, steps: int) -> float:
        """The u of a noise level on the curve, before any terminal stretch."""


shift_registry = Registry("fc2.shift", base=BaseShift)
Shift = SerializeAsAny[
    Annotated[
        BaseShift,
        RegistryUnion(shift_registry, "type", number_as=("constant", "shift_value")),
    ]
]


class FactorShift(BaseShift):
    """f(u) = s u / (1 + (s - 1) u): the odds of each noise level scaled by s."""

    @abstractmethod
    def factor(self, seq_len: int, steps: int) -> float: ...

    def row_factor(self, row: Row, steps: int) -> float:
        h, w = row["image_size"]
        # A tiled model sees only a fraction of the latent sequence.
        height, width = row.get("model_image_size", (h, w))
        if self.image_seq_len_from == "actual":
            seq_len = row["noisy_latents"].shape[1] * height * width // (h * w)
        else:
            seq_len = height * width // 256
        return self.factor(seq_len, steps)

    def inverse(self, row: Row, sigma: float, steps: int) -> float:
        s = self.row_factor(row, steps)
        return sigma / (sigma + s * (1 - sigma))

    def transform(self, row: Row, u: Tensor, steps: int) -> Tensor:
        s = self.row_factor(row, steps)

        def shift(t: Tensor) -> Tensor:
            return s * t / (1 + (s - 1) * t)

        if self.diffusers_grid:
            if u[0] != 1 or u[-1] != 0:
                raise ValueError(
                    "diffusers_grid is defined on a full 1 -> 0 grid; a partial grid "
                    "needs custom_sigmas."
                )
            # The last positive point is shifted twice by set_timesteps.
            n = len(u) - 1
            end = float(shift(u.new_tensor(1 / self.diffusers_grid)))
            inner = end + (1 - end) * (u * n - 1) / (n - 1)
            return torch.where(u * n >= 1, shift(inner), 0)
        sigma = shift(u)
        if self.shift_terminal and len(u) >= 3 and u[-1] == 0:
            scale = (1 - sigma[-2]) / (1 - self.shift_terminal)
            sigma = torch.where(sigma > 0, 1 - (1 - sigma) / scale, sigma)
        return sigma


@shift_registry.register("constant")
class ConstantShift(FactorShift):
    """A resolution-independent factor. The default 1 is no shift."""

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
    """Ideogram 4's grid: sigma = expit(mean + std ndtri(u)), the mean raised by
    `0.5 ln(pixels / base_pixels)`. The factor options do not apply.

    The official loop clamps its grid to a logsnr window, which only moves its
    two endpoints (to 1 - 1.2e-4 and 5.5e-4). A grid here runs from the row's
    sigma to `sigma_end` instead.
    """

    type: Literal["logit_normal"] = "logit_normal"
    mean: float = 0.0
    std: float = 1.5
    base_pixels: int = 512 * 512

    def row_mean(self, row: Row) -> float:
        h, w = row.get("model_image_size", row["image_size"])
        return self.mean + 0.5 * math.log(h * w / self.base_pixels)

    def transform(self, row: Row, u: Tensor, steps: int) -> Tensor:
        z = torch.special.ndtri(u.double())
        return torch.special.expit(self.row_mean(row) + self.std * z).to(u.dtype)

    def inverse(self, row: Row, sigma: float, steps: int) -> float:
        logit = torch.special.logit(torch.tensor(sigma, dtype=torch.float64))
        return float(torch.special.ndtr((logit - self.row_mean(row)) / self.std))


if __name__ == "__main__":
    from pydantic import TypeAdapter
    from rich import print

    # Golden grids from diffusers' FlowMatchEulerDiscreteScheduler with
    # `time_shift_type="exponential"` and `mu = compute_empirical_mu(...)` (the
    # FLUX.2 Klein scheduler config), sigmas = linspace(1, 1/steps, steps).
    golden = {
        (1024, 20): (6.796091, [1.0, 0.992315, 0.983914, 0.974691], 0.263454),
        (1024, 28): (6.418449, [1.0, 0.994263, 0.988157, 0.981647], 0.192063),
        (4096, 50): (7.563629, [1.0, 0.997309, 0.994521, 0.991632], 0.133719),
    }
    flux2 = Flux2Shift()
    for (seq_len, steps), (factor, head, last) in golden.items():
        assert abs(flux2.factor(seq_len, steps) - factor) < 1e-5
        side = 16 * int(seq_len**0.5)
        row = Row(image_size=(side, side), noisy_latents=torch.zeros(1, seq_len, 1))
        u = torch.linspace(1.0, 1.0 / steps, steps, dtype=torch.float64)
        shifted = flux2.transform(row, u, steps)
        assert torch.allclose(
            shifted[:4], torch.tensor(head, dtype=torch.float64), atol=2e-6
        ), (seq_len, steps, shifted[:4])
        assert abs(shifted[-1].item() - last) < 2e-6, (seq_len, steps, shifted[-1])
        assert abs(flux2.inverse(row, float(shifted[2]), steps) - 1 + 2 / steps) < 1e-6
    print("flux2: diffusers' golden grids and the inverse of the curve")

    constant = TypeAdapter(Shift).validate_python(3.0)
    assert isinstance(constant, ConstantShift) and constant.shift_value == 3.0

    # Ideogram 4's V4_QUALITY_48 at 1024²: the official LogitNormalSchedule over
    # linspace(0, 1, 49), t = clamp(1 - expit(mu + std ndtri(u))), read as 1 - t.
    steps, mean, std = 48, 0.5 * math.log(4.0), 1.5
    u = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float32).double()
    t = (1 - torch.special.expit(mean + std * torch.special.ndtri(u))).clamp(
        1 / (1 + math.exp(9.0)), 1 / (1 + math.exp(-7.5))
    )
    official = (1 - t.float()).flip(0)
    row = Row(image_size=(1024, 1024), noisy_latents=torch.zeros(1, 4096, 1))
    ours = torch.tensor(LogitNormalShift().sigmas(row, steps))
    interior = (ours[1:-1] - official[1:-1]).abs().max().item()
    assert interior < 1e-6, interior
    print(
        f"logit_normal: 48 steps at 1024² match the official interior ({interior:.1e})"
    )

    # A grid split at a point of the full grid lies on the full grid's curve,
    # for an invertible curve with or without a step-dependent factor.
    for shift in (ConstantShift(shift_value=3.0), LogitNormalShift(), flux2):
        whole = shift.sigmas(row, 20)
        head = shift.sigmas(row, 15, 1.0, whole[15])
        tail = shift.sigmas(row, 5, whole[15], 0.0)
        if shift is flux2:  # each piece sees the factor of its own spacing
            assert head[1] != whole[1]
            continue
        torch.testing.assert_close(torch.tensor(head + tail[1:]), torch.tensor(whole))
    # The terminal stretch and diffusers' grid only shape a grid that ends at 0.
    plain, terminal = (
        ConstantShift(shift_value=3.0, shift_terminal=value) for value in (None, 0.1)
    )
    assert abs(terminal.sigmas(row, 6)[-2] - 0.1) < 1e-6
    assert terminal.sigmas(row, 6, 1.0, 0.5) == plain.sigmas(row, 6, 1.0, 0.5)
    try:
        ConstantShift(diffusers_grid=1000).sigmas(row, 4, 0.6, 0.0)
    except ValueError as error:
        assert "custom_sigmas" in str(error)
    else:
        raise AssertionError("diffusers_grid must reject a partial grid")
    print(
        "[green]shift: partial grids on the full curve, full-grid-only options[/green]"
    )
