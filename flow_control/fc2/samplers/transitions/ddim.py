"""DDIM in flow form: through the predicted endpoints, with optional noise."""

import math
from typing import Literal

import torch
from torch import Tensor

from flow_control.fc2.runtime import Row

from ..base import transition_registry
from .base import GaussianStep, GaussianTransition


def ddim_moments(
    x: Tensor, velocity: Tensor, sigma: float, sigma_next: float, eta: float
) -> tuple[Tensor, Tensor]:
    """`(mean, noise std)` of the DDIM update. With `eta` 0 the mean is the
    deterministic step."""
    sigma_t = x.new_tensor(sigma)
    sigma_next_t = x.new_tensor(sigma_next)
    pred_original_sample = x - sigma_t * velocity
    std_dev_t = eta * sigma_next_t
    dt_sqrt = torch.sqrt(
        torch.clamp(
            1.0
            - sigma_next_t**2
            * (1 - sigma_t) ** 2
            / (sigma_t**2 * (1 - sigma_next_t) ** 2),
            min=0.0,
        )
    )
    noise_scale = std_dev_t * dt_sqrt
    noise_pred = (x - (1 - sigma_t) * pred_original_sample) / sigma_t
    mean = (1 - sigma_next_t) * pred_original_sample + torch.sqrt(
        torch.clamp(sigma_next_t**2 - noise_scale**2, min=0.0)
    ) * noise_pred
    return mean, noise_scale


@transition_registry.register("ddim")
class DdimTransition(GaussianTransition):
    type: Literal["ddim"] = "ddim"

    def distribution(self, point: Row, velocity: Tensor) -> GaussianStep:
        mean, std = ddim_moments(
            point["noisy_latents"].float(),
            velocity.float(),
            point["sigma"],
            point["sigma_next"],
            self.eta,
        )
        return GaussianStep(mean, std, std)

    def deterministic(self, point: Row, velocity: Tensor) -> Tensor:
        return ddim_moments(
            point["noisy_latents"], velocity, point["sigma"], point["sigma_next"], 0.0
        )[0]

    def kappa(self, point: Row) -> float:
        sigma, end = point["sigma"], point["sigma_next"]
        if sigma == 1:
            return 1.0
        numerator = sigma * (1 - end)
        noise_squared = (self.eta * end) ** 2 * max(
            1 - end**2 * (1 - sigma) ** 2 / numerator**2, 0.0
        )
        sigma_down = math.sqrt(max(end**2 - noise_squared, 0.0))
        return numerator / (numerator - (1 - sigma) * sigma_down)


if __name__ == "__main__":
    import asyncio

    from rich import print

    from flow_control.fc2.samplers.base import Replay, begin

    async def velocity(row: Row, /, *, variant: str = "default") -> Tensor:
        return torch.tanh(row["noisy_latents"])

    rng = torch.Generator().manual_seed(0)
    step = {"sigma": 0.8, "sigma_next": 0.5, "step_index": 1, "step_count": 4}
    row = Row(noisy_latents=torch.randn(1, 3, 4, generator=rng), **step)
    v = torch.tanh(row["noisy_latents"])

    # Without noise the step lands on the interpolation of the predicted
    # endpoints, which for a flow is the Euler step.
    ode = asyncio.run(DdimTransition().start(velocity)(row))
    torch.testing.assert_close(ode, row["noisy_latents"] - 0.3 * v)

    # With noise: the noise direction shrinks so that the variance adds back
    # up to sigma_next. The step is recorded once, with its kappa.
    transition = DdimTransition(eta=0.7)
    replay = Replay()
    asyncio.run(
        transition.start(velocity)(begin(row | {"sampling_seed": 1, "replay": replay}))
    )
    (saved,) = replay.steps
    dist = transition.distribution(saved, v)
    x0, eps = row["noisy_latents"] - 0.8 * v, row["noisy_latents"] + 0.2 * v
    down = math.sqrt(0.5**2 - dist.scale.item() ** 2)
    torch.testing.assert_close(dist.mean, 0.5 * x0 + down * eps)
    assert saved["kappa"] == transition.kappa(row)

    # kappa is the endpoint term's share of the velocity coefficient of the
    # mean, -sigma (1 - sigma_next) over d mean / d v: CFG++ keeps the mean.
    for eta in (0.0, 0.7):
        moved = (
            ddim_moments(row["noisy_latents"], v + 1, 0.8, 0.5, eta)[0]
            - ddim_moments(row["noisy_latents"], v, 0.8, 0.5, eta)[0]
        )
        kappa = DdimTransition(eta=eta).kappa(row)
        assert abs(kappa - (-0.8 * 0.5) / moved.mean().item()) < 1e-5, eta
    print("[green]ddim: ODE step, noisy moments, replay and kappa ok[/green]")
