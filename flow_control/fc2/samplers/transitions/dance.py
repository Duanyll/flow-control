"""DanceGRPO's SDE step: Euler plus a score correction and noise of eta sqrt(dt)."""

from typing import Literal

import torch
from torch import Tensor

from flow_control.fc2.runtime import Row

from ..base import transition_registry
from .base import GaussianStep, GaussianTransition


@transition_registry.register("dance")
class DanceTransition(GaussianTransition):
    type: Literal["dance"] = "dance"

    def distribution(self, point: Row, velocity: Tensor) -> GaussianStep:
        x, velocity = point["noisy_latents"].float(), velocity.float()
        sigma = x.new_tensor(point["sigma"])
        end = x.new_tensor(point["sigma_next"])
        dsigma = end - sigma
        pred_original_sample = x - sigma * velocity
        std = self.eta * torch.sqrt(sigma - end)
        score = -(x - pred_original_sample * (1 - sigma)) / sigma**2
        mean = x + dsigma * velocity - 0.5 * self.eta**2 * score * dsigma
        return GaussianStep(mean, std, std)


if __name__ == "__main__":
    from rich import print

    rng = torch.Generator().manual_seed(0)
    x, v = torch.randn(2, 1, 32, 8, generator=rng)
    row = Row(noisy_latents=x, sigma=0.8, sigma_next=0.6)

    # The score of the flow's noising kernel at x given the predicted
    # endpoint is -(x - (1 - sigma) x0) / sigma^2. The mean adds half of
    # eta^2 times it per unit of sigma travelled, on top of the Euler step.
    transition = DanceTransition(eta=0.7)
    dist = transition.distribution(row, v)
    euler = transition.deterministic(row, v)
    x0 = x - 0.8 * v
    torch.testing.assert_close(
        dist.mean - euler, 0.5 * 0.49 * (x - 0.2 * x0) / 0.64 * -0.2
    )
    torch.testing.assert_close(dist.scale, torch.tensor(0.7 * 0.2**0.5))
    print("[green]dance: score-corrected mean and eta sqrt(dt) noise ok[/green]")
