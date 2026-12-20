"""Distributions over the noise level of a training point."""

import math
from abc import ABC, abstractmethod
from typing import Annotated, Literal

import torch
from pydantic import Field, NonNegativeFloat, PositiveFloat, SerializeAsAny
from torch import Tensor

from flow_control.fc2.runtime import Config
from flow_control.utils.registry import Registry, RegistryUnion


class BaseTimestepWeighting(Config, ABC):
    @abstractmethod
    def sample_timesteps(self, count: int, generator: torch.Generator) -> Tensor:
        """`count` sigmas in `[0, 1]` on the host. The caller keys the CPU
        generator, so a draw depends on neither batching nor restarts."""


timestep_weighting_registry = Registry(
    "fc2.timestep_weighting", base=BaseTimestepWeighting
)
TimestepWeighting = SerializeAsAny[
    Annotated[BaseTimestepWeighting, RegistryUnion(timestep_weighting_registry, "type")]
]


def _timeshift(shift: float, t: Tensor) -> Tensor:
    """Multiply the odds `t / (1 - t)` by `shift`."""
    return shift * t / (1.0 + (shift - 1.0) * t)


@timestep_weighting_registry.register("uniform")
class UniformTimestepWeighting(BaseTimestepWeighting):
    type: Literal["uniform"] = "uniform"

    def sample_timesteps(self, count: int, generator: torch.Generator) -> Tensor:
        return torch.rand(count, generator=generator)


@timestep_weighting_registry.register("mode")
class ModeTimestepWeighting(BaseTimestepWeighting):
    """SD3's mode sampling with heavy tails (Esser et al. 2024)."""

    type: Literal["mode"] = "mode"
    scale: float = 1.29

    def sample_timesteps(self, count: int, generator: torch.Generator) -> Tensor:
        u = torch.rand(count, generator=generator)
        return 1 - u - self.scale * (torch.cos(math.pi * u / 2) ** 2 - 1 + u)


@timestep_weighting_registry.register("power_law")
class PowerLawTimestepWeighting(BaseTimestepWeighting):
    """RAM's sampler: `p(sigma) ∝ sigma^alpha` on the unshifted grid, then the
    rollout sampler's shift.

    The reference (`AndreasBergmeister/ram`, `scripts/training_sd3.py`) draws
    rank `i` of the 1000-point scheduler grid with weight `(1 - i/1000)^alpha`
    and trains at the shifted sigma of that rank. `shift` must repeat the
    sampler's shift factor (SD3.5: 3). At `shift = 1` far less mass sits at the
    noise end than in the reference on a shifted model: `p(t > 0.7)` is about
    0.51 against 0.81 at shift 3.
    """

    type: Literal["power_law"] = "power_law"
    alpha: float = Field(default=1.0, gt=-1)
    shift: PositiveFloat = 1.0

    def sample_timesteps(self, count: int, generator: torch.Generator) -> Tensor:
        u = torch.rand(count, generator=generator)
        return _timeshift(self.shift, u ** (1.0 / (self.alpha + 1.0)))


# The shifted members bias draws towards noise for high-dimensional latents:
# https://bfl.ai/techblog/representation-comparison/index.html


@timestep_weighting_registry.register("shifted_uniform")
class ShiftedUniformTimestepWeighting(BaseTimestepWeighting):
    """Density `shift / (shift + (1 - shift) t)^2`."""

    type: Literal["shifted_uniform"] = "shifted_uniform"
    shift: PositiveFloat = 1.0

    def sample_timesteps(self, count: int, generator: torch.Generator) -> Tensor:
        return _timeshift(self.shift, torch.rand(count, generator=generator))


@timestep_weighting_registry.register("logit_normal")
class LogitNormalTimestepWeighting(BaseTimestepWeighting):
    type: Literal["logit_normal"] = "logit_normal"
    mean: float = 0.0
    std: NonNegativeFloat = 1.0

    @property
    def location(self) -> float:
        """Mean of the normal that the logit of a draw follows."""
        return self.mean

    def sample_timesteps(self, count: int, generator: torch.Generator) -> Tensor:
        return torch.normal(
            self.location, self.std, size=(count,), generator=generator
        ).sigmoid()


@timestep_weighting_registry.register("shifted_logit_normal")
class ShiftedLogitNormalTimestepWeighting(LogitNormalTimestepWeighting):
    """The logit-normal draw shifted, which moves its location by `log(shift)`."""

    type: Literal["shifted_logit_normal"] = "shifted_logit_normal"
    shift: PositiveFloat = 1.0

    @property
    def location(self) -> float:
        return self.mean + math.log(self.shift)


def _logit_normal_mode(mu: float, sigma: float) -> float:
    """Newton's method on `logit(t) - mu - sigma^2 (2t - 1) = 0`."""
    t = 1.0 / (1.0 + math.exp(-mu))
    for _ in range(20):
        logit_t = math.log(t / (1.0 - t))
        g = logit_t - mu - sigma**2 * (2.0 * t - 1.0)
        dg = 1.0 / (t * (1.0 - t)) - 2.0 * sigma**2
        t = max(1e-6, min(1.0 - 1e-6, t - g / dg))
    return t


def _logit_normal_pdf(t: float, mu: float, sigma: float) -> float:
    logit_t = math.log(t / (1.0 - t))
    return math.exp(-((logit_t - mu) ** 2) / (2.0 * sigma**2)) / (
        sigma * math.sqrt(2.0 * math.pi) * t * (1.0 - t)
    )


def _logit_normal_cdf(t: float, mu: float, sigma: float) -> float:
    logit_t = math.log(t / (1.0 - t))
    return 0.5 * (1.0 + math.erf((logit_t - mu) / (sigma * math.sqrt(2.0))))


@timestep_weighting_registry.register("plateau_logit_normal")
class PlateauLogitNormalTimestepWeighting(ShiftedLogitNormalTimestepWeighting):
    """The shifted logit-normal density up to its mode `t*`, then constant at
    its value there up to 1, which moves mass to high noise."""

    type: Literal["plateau_logit_normal"] = "plateau_logit_normal"

    def sample_timesteps(self, count: int, generator: torch.Generator) -> Tensor:
        mu, sigma = self.location, self.std
        mode = _logit_normal_mode(mu, sigma)
        peak = _logit_normal_pdf(mode, mu, sigma)
        below = _logit_normal_cdf(mode, mu, sigma)
        total = below + (1.0 - mode) * peak

        u = torch.rand(count, generator=generator)
        # Inverse CDFs: sigmoid(mu + sigma Phi^-1(u total)) below the mode, a
        # line above it.
        clamped = (u * total).clamp(1e-6, 1.0 - 1e-6)
        curve = torch.sigmoid(
            mu + sigma * math.sqrt(2.0) * torch.erfinv(2.0 * clamped - 1.0)
        )
        plateau = (mode + (u * total - below) / peak).clamp(0.0, 1.0)
        return torch.where(u <= below / total, curve, plateau)


if __name__ == "__main__":
    from pydantic import TypeAdapter
    from rich import print

    def draw(weighting: BaseTimestepWeighting, count: int = 100_000) -> Tensor:
        return weighting.sample_timesteps(count, torch.Generator().manual_seed(0))

    adapter = TypeAdapter(TimestepWeighting)
    for config in (
        "uniform",
        "mode",
        {"type": "shifted_uniform", "shift": 4.63},
        {"type": "shifted_logit_normal", "shift": 4.63},
        {"type": "plateau_logit_normal", "shift": 4.63},
        {"type": "plateau_logit_normal", "mean": -0.5, "std": 0.7},
        {"type": "power_law", "alpha": 2.0},
    ):
        weighting = adapter.validate_python(config)
        samples = draw(weighting)
        assert samples.shape == (100_000,) and samples.dtype == torch.float32
        assert ((samples >= 0) & (samples <= 1)).all(), config
        assert torch.equal(samples, draw(weighting)), config
        print(f"{config}: mean {samples.mean():.4f} std {samples.std():.4f}")

    # Shifting moves the median of a draw to shift / (1 + shift).
    for config in ("shifted_uniform", "shifted_logit_normal"):
        median = draw(adapter.validate_python({"type": config, "shift": 3.0})).median()
        assert abs(median.item() - 0.75) < 0.01, (config, median)
    # The plateau holds the density of its mode up to 1: a flat histogram there.
    plateau = draw(adapter.validate_python({"type": "plateau_logit_normal"}))
    counts = torch.histc(plateau[plateau > 0.55], bins=5, min=0.55, max=1.0)
    assert (counts / counts.mean() - 1).abs().max() < 0.05, counts
    # Power law, alpha 1: p(t > 0.7) = 1 - 0.7^2 unshifted; at shift 3 the event
    # is sigma > 0.4375, as on the reference's rank-weighted 1000-point grid.
    plain = draw(PowerLawTimestepWeighting())
    shifted = draw(PowerLawTimestepWeighting(shift=3.0))
    assert abs((plain > 0.7).float().mean().item() - 0.51) < 0.01
    assert abs((shifted > 0.7).float().mean().item() - 0.809) < 0.01
    print("[green]timestep distributions ok[/green]")
