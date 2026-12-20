"""Multistep DPM-Solver++: a grid that keeps the model's endpoints of earlier steps."""

from typing import Literal

import torch
from torch import Tensor

from flow_control.fc2.runtime import Row

from ..base import Advance, Prediction, Velocity, sampler_registry
from ..predictions.model import ModelPrediction
from ..transitions.ddim import ddim_moments
from .grid import BaseGrid


def half_log_snr(sigma: Tensor) -> Tensor:
    """`lambda = log(alpha / sigma)` of the flow schedule `alpha = 1 - sigma`:
    the time variable of the exponential integrators."""
    return torch.log(1 - sigma) - torch.log(sigma)


def dpm_first_order(x0: Tensor, x: Tensor, sigma: Tensor, sigma_next: Tensor) -> Tensor:
    alpha_t, sigma_t = 1 - sigma_next, sigma_next
    h = half_log_snr(sigma_next) - half_log_snr(sigma)
    return (sigma_t / sigma) * x - (alpha_t * (torch.exp(-h) - 1.0)) * x0


def dpm_second_order(
    m0: Tensor,
    m1: Tensor,
    x: Tensor,
    sigma: Tensor,
    sigma_next: Tensor,
    sigma_prev: Tensor,
) -> Tensor:
    """The update from `sigma` with the endpoints `m0` there and `m1` at `sigma_prev`."""
    alpha_t, sigma_t = 1 - sigma_next, sigma_next
    lambda_t, lambda_s0, lambda_s1 = (
        half_log_snr(sigma_next),
        half_log_snr(sigma),
        half_log_snr(sigma_prev),
    )
    h = lambda_t - lambda_s0
    r0 = (lambda_s0 - lambda_s1) / h
    d1 = (1.0 / r0) * (m0 - m1)
    return (
        (sigma_t / sigma) * x
        - (alpha_t * (torch.exp(-h) - 1.0)) * m0
        - 0.5 * (alpha_t * (torch.exp(-h) - 1.0)) * d1
    )


@sampler_registry.register("dpm")
class DpmSampler(BaseGrid):
    """Multistep DPM-Solver++ in x0-prediction form. The first and the last
    step are DDIM steps.

    The prediction sees the step's point with `step_index` and `step_count`
    but no `sigma_next`: the solver combines velocities at the point, which a
    flow map that reads the step's target does not return.
    """

    type: Literal["dpm"] = "dpm"
    prediction: Prediction = ModelPrediction()
    order: Literal[1, 2]

    def start(self, velocity: Velocity) -> Advance:
        predict = self.prediction.start(velocity)

        async def advance(row: Row) -> Row:
            previous: tuple[Tensor, float] | None = None  # endpoint and sigma

            async def step(point: Row) -> Tensor:
                nonlocal previous
                x = point["noisy_latents"]
                sigma, end = point["sigma"], point["sigma_next"]
                v = await predict(point.without("sigma_next"))
                sigma_t = x.new_tensor(sigma)
                x0 = x - sigma_t * v
                if point["step_index"] in (0, self.steps - 1):
                    x = ddim_moments(x, v, sigma, end, 0.0)[0]
                elif self.order == 1:
                    x = dpm_first_order(x0, x, sigma_t, x.new_tensor(end))
                else:
                    assert previous is not None  # the first step is DDIM
                    m1, sigma_prev = previous
                    x = dpm_second_order(
                        x0, m1, x, sigma_t, x.new_tensor(end), x.new_tensor(sigma_prev)
                    )
                previous = (x0, sigma)
                return x

            return await self.walk(row, lambda index: step)

        return advance


if __name__ == "__main__":
    import asyncio
    from itertools import pairwise

    from pydantic import TypeAdapter
    from rich import print

    from flow_control.fc2.samplers import Sampler, begin
    from flow_control.fc2.samplers.trajectories.grid import GridSampler

    # Gaussian data N(mu, s^2) has the exact velocity below, and the ODE keeps
    # the standardized latent, so x(0) = mu + s * x(1).
    mu, s = 0.5, 1.0

    async def velocity(row: Row, /, *, variant: str = "default") -> Tensor:
        x, sigma = row["noisy_latents"], row["sigma"]
        alpha = 1 - sigma
        x0 = mu + alpha * s**2 / (alpha**2 * s**2 + sigma**2) * (x - alpha * mu)
        return (x - x0) / sigma

    codec = TypeAdapter(Sampler)
    noise = torch.randn(1, 64, 4, generator=torch.Generator().manual_seed(0))
    row = Row(noisy_latents=noise, image_size=(16, 32))

    def final(order: int, steps: int) -> Tensor:
        settings = {"type": "dpm", "order": order, "steps": steps}
        sampler = codec.validate_python(settings)
        assert codec.validate_json(codec.dump_json(sampler)) == sampler
        state = asyncio.run(sampler.start(velocity)(begin(row)))
        assert len(state["sigmas"]) == steps + 1 and state["sigma"] == 0.0
        return state["noisy_latents"]

    # First order is DDIM, which in flow form is the Euler grid; its error
    # halves with the step size. The second-order term cuts it severalfold.
    first: list[float] = []
    second: list[float] = []
    for steps in (6, 12, 24):
        euler = asyncio.run(GridSampler(steps=steps).start(velocity)(begin(row)))
        torch.testing.assert_close(final(1, steps), euler["noisy_latents"])
        for order, errors in ((1, first), (2, second)):
            errors.append((final(order, steps) - mu - s * noise).abs().max().item())
    assert all(1.8 < a / b < 2.2 for a, b in pairwise(first)), first
    assert all(b < a / 3 for a, b in zip(first, second, strict=True)), second
    print(f"dpm: max error order 1 {first}, order 2 {second}")

    # The prediction sees the grid position but not the step's target.
    seen: list[Row] = []

    async def spy(row: Row, /, *, variant: str = "default") -> Tensor:
        seen.append(row)
        return await velocity(row)

    asyncio.run(DpmSampler(order=2, steps=3).start(spy)(begin(row)))
    assert [(p["step_index"], p["step_count"]) for p in seen] == [
        (0, 3),
        (1, 3),
        (2, 3),
    ]
    assert not any("sigma_next" in p for p in seen)
    print(
        "[green]dpm: Euler at first order, second order helps, prediction rows[/green]"
    )
