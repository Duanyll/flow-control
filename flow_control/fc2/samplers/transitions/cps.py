"""Coefficients-preserving sampling: noise that keeps the step on the schedule."""

import math
from typing import Literal

import torch
from torch import Tensor

from flow_control.fc2.runtime import Row

from ..base import transition_registry
from .base import GaussianStep, GaussianTransition


@transition_registry.register("cps")
class CpsTransition(GaussianTransition):
    """`eta` 1 replaces all noise of the next point. The likelihood is the
    unnormalized residual, the objective CPS trains with."""

    type: Literal["cps"] = "cps"

    def distribution(self, point: Row, velocity: Tensor) -> GaussianStep:
        x, velocity = point["noisy_latents"].float(), velocity.float()
        sigma = x.new_tensor(point["sigma"])
        end = x.new_tensor(point["sigma_next"])
        std = end * math.sin(self.eta * math.pi / 2)
        pred_original_sample = x - sigma * velocity
        noise_estimate = x + velocity * (1 - sigma)
        mean = pred_original_sample * (1 - end) + noise_estimate * torch.sqrt(
            end**2 - std**2
        )
        return GaussianStep(mean, std, std)

    def log_prob(self, step: GaussianStep, sample: Tensor) -> Tensor:
        residual = -((sample.detach().float() - step.mean) ** 2)
        return residual.mean()


if __name__ == "__main__":
    import asyncio

    from rich import print

    from flow_control.fc2.samplers.base import Replay, begin

    async def velocity(row: Row, /, *, variant: str = "default") -> Tensor:
        return torch.tanh(row["noisy_latents"])

    rng = torch.Generator().manual_seed(0)
    step = {"sigma": 0.8, "sigma_next": 0.5, "step_index": 1, "step_count": 4}
    row = Row(noisy_latents=torch.randn(1, 64, 16, generator=rng), **step)

    # eta 1: the next point is the predicted endpoint plus fresh noise of
    # exactly sigma_next, so x0 + noise lands on the schedule.
    transition = CpsTransition(eta=1.0)
    replay = Replay()
    seeded = begin(row | {"sampling_seed": 3, "replay": replay})
    sample = asyncio.run(transition.start(velocity)(seeded))
    x0 = row["noisy_latents"] - 0.8 * torch.tanh(row["noisy_latents"])
    noise = torch.randn(1, 64, 16, generator=torch.Generator().manual_seed(3))
    torch.testing.assert_close(sample, 0.5 * x0 + 0.5 * noise)

    # The likelihood is minus the mean squared residual, with no scale term.
    (saved,) = replay.steps
    dist = transition.distribution(saved, torch.tanh(saved["noisy_latents"]))
    residual = (saved["next_latents"] - dist.mean).square().mean()
    torch.testing.assert_close(saved["log_prob"], -residual)
    assert transition.log_prob(dist, dist.mean + 1) == -1
    print("[green]cps: eta 1 renoise, residual likelihood ok[/green]")
