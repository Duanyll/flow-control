"""Flow Euler: the ODE step, and the SDE step with the same marginals."""

from typing import Literal

import torch
from pydantic import PositiveFloat
from torch import Tensor

from flow_control.fc2.runtime import Row

from ..base import transition_registry
from .base import GaussianStep, GaussianTransition


@transition_registry.register("euler")
class EulerTransition(GaussianTransition):
    type: Literal["euler"] = "euler"

    def distribution(self, point: Row, velocity: Tensor) -> GaussianStep:
        x = point["noisy_latents"].float()
        sigma = x.new_tensor(point["sigma"])
        end = x.new_tensor(point["sigma_next"])
        dt = end - sigma
        # At the noise endpoint, use the next grid point for the denominator.
        denom = end if point["sigma"] == 1 else sigma
        diffusion = self.eta * torch.sqrt(sigma / (1 - denom))
        correction = diffusion.square() / (2 * sigma)
        mean = (
            x * (1 + correction * dt)
            + velocity.float() * (1 + correction * (1 - sigma)) * dt
        )
        return GaussianStep(mean, diffusion * torch.sqrt(-dt), diffusion)

    def kappa(self, point: Row) -> float:
        sigma, end = point["sigma"], point["sigma_next"]
        if sigma == 1:
            return 1.0
        return sigma * (1 - end) / ((1 + self.eta**2 / 2) * (sigma - end))


@transition_registry.register("sde_euler")
class SdeEulerTransition(EulerTransition):
    """`euler` with noise on by default."""

    type: Literal["sde_euler"] = "sde_euler"
    eta: PositiveFloat = 0.5


if __name__ == "__main__":
    import asyncio

    from rich import print

    from flow_control.fc2.samplers.base import Replay, begin

    # One stochastic step: reproducible from the seed, recorded for replay with
    # the density of the drawn sample, and the same density when replayed.
    async def velocity(row: Row, /, *, variant: str = "default") -> Tensor:
        return row["noisy_latents"] * 0.5

    rng = torch.Generator().manual_seed(0)
    step = {"sigma": 0.8, "sigma_next": 0.6, "step_index": 1, "step_count": 4}
    row = Row(noisy_latents=torch.randn(1, 3, 4, generator=rng), **step)
    transition = SdeEulerTransition(eta=0.7)
    assert transition.extra_inputs == {"sampling_seed", "tiling"}
    assert "sampling_seed" not in EulerTransition().extra_inputs

    replay = Replay()
    seeded = begin(row | {"sampling_seed": 5, "replay": replay})
    first = asyncio.run(transition.start(velocity)(seeded))
    again = asyncio.run(transition.start(velocity)(begin(row | {"sampling_seed": 5})))
    assert torch.equal(first, again) and len(replay.steps) == 1
    (saved,) = replay.steps
    assert saved["transition"] is transition and saved["step_index"] == 1
    assert saved["kappa"] == transition.kappa(row)
    dist = transition.distribution(saved, saved["noisy_latents"] * 0.5)
    assert torch.equal(
        transition.log_prob(dist, saved["next_latents"]), saved["log_prob"]
    )

    # The last step of a grid and a transition without noise take the ODE step.
    last = row | {"sigma_next": 0.0}
    ode = asyncio.run(EulerTransition().start(velocity)(row))
    torch.testing.assert_close(ode, row["noisy_latents"] * (1 - 0.5 * 0.2))
    assert torch.equal(
        asyncio.run(transition.start(velocity)(last)),
        asyncio.run(EulerTransition().start(velocity)(last)),
    )
    try:
        asyncio.run(transition.start(velocity)(row))
    except ValueError as error:
        assert "sampling_seed" in str(error)
    else:
        raise AssertionError("noise without a seeded call must be rejected")
    print("[green]euler: seeded step, replay record and ODE fallback ok[/green]")
