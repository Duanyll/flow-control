"""SA-Solver: a stochastic Adams predictor-corrector in data-prediction form."""

from typing import Literal

import torch
from torch import Tensor

from flow_control.fc2.runtime import Row

from ..base import Advance, Prediction, Velocity, randn, sampler_registry
from ..predictions.model import ModelPrediction
from .dpm import half_log_snr
from .grid import BaseGrid


@sampler_registry.register("sa")
class SaSampler(BaseGrid):
    """Second-order SA-Solver (data prediction, predictor-corrector) of the AWM
    SD3.5 recipe.

    The model's endpoint at each time corrects the step that reached it and
    predicts the next. The grid returns the endpoint at its penultimate time
    and labels it with the last. Steps whose target lies inside the
    stochasticity band draw noise from the call's generator.
    No step has a density, so nothing is recorded for a replay.
    """

    type: Literal["sa"] = "sa"
    prediction: Prediction = ModelPrediction()
    eta: float = 0.4
    stochasticity_start: float = 0.3
    stochasticity_end: float = 0.9
    initial_time: float = 1.0 - 1e-3
    adjust_penultimate_time: bool = True
    """Halve the time before the last, so the endpoint returned is the model's
    at a lower sigma."""

    @property
    def extra_inputs(self) -> set[str]:
        return super().extra_inputs | ({"sampling_seed"} if self.eta else set())

    def tau(self, t: float) -> float:
        """The stochasticity of the step that ends at `t`."""
        inside = self.stochasticity_start <= t <= self.stochasticity_end
        return self.eta if inside else 0.0

    def sigmas(self, row: Row) -> list[float]:
        times = super().sigmas(row)
        times[0] = min(times[0], self.initial_time)
        if self.adjust_penultimate_time:
            times[-2] = times[-3] / 2.0
        return times

    def start(self, velocity: Velocity) -> Advance:
        predict = self.prediction.start(velocity)

        async def advance(row: Row) -> Row:
            times = self.sigmas(row)

            async def endpoint(x: Tensor, index: int) -> Tensor:
                """The model's clean latents from `x` at `times[index]`."""
                sigma = times[index]
                position = {"step_index": index, "step_count": self.steps}
                v = await predict(row | {"noisy_latents": x, "sigma": sigma} | position)
                return x - x.new_tensor(sigma) * v

            x = row["noisy_latents"]
            models = [await endpoint(x, 0)]
            history = [times[0]]
            for index in range(1, self.steps):
                t_next = times[index]
                tau = self.tau(t_next)
                order: Literal[1, 2] = 1 if len(models) < 2 else 2
                noise = randn(row) if tau > 0.0 else torch.zeros_like(x)
                t, tau_t = x.new_tensor(t_next), x.new_tensor(tau)
                time_list = [x.new_tensor(value) for value in history]
                predicted = sa_update(
                    x, tau_t, models, time_list, noise, t, order, corrector=False
                )
                model = await endpoint(predicted, index)
                if order == 2:
                    x = sa_update(
                        x,
                        tau_t,
                        [*models, model],
                        time_list,
                        noise,
                        t,
                        2,
                        corrector=True,
                    )
                else:
                    x = predicted
                models, history = [*models, model][-2:], [*history, t_next][-2:]
            return self.finish(row, models[-1], times)

        return advance


def sa_update(
    x: Tensor,
    tau: Tensor,
    models: list[Tensor],
    time_history: list[Tensor],
    noise: Tensor,
    t: Tensor,
    order: Literal[1, 2],
    corrector: bool,
) -> Tensor:
    """One Adams-Bashforth (predictor) or Adams-Moulton (corrector) SA-Solver
    update from `x` at `time_history[-1]` to `t`."""
    lambda_t, lambda_prev = half_log_snr(t), half_log_snr(time_history[-1])
    h = lambda_t - lambda_prev
    times = [*time_history, t] if corrector else time_history
    lambda_list = [half_log_snr(times[-(i + 1)]) for i in range(order)]
    scale = 1.0 + tau**2
    start, end = scale * lambda_prev, scale * lambda_t
    exp_delta = torch.exp(-(end - start))
    integral_0 = torch.exp(end) * (1.0 - exp_delta) / scale
    if order == 1:
        coefficients = [integral_0]
    else:
        integral_1 = (
            torch.exp(end) * ((end - 1.0) - (start - 1.0) * exp_delta) / scale**2
        )
        lambda_0, lambda_1 = lambda_list
        denominator = lambda_0 - lambda_1
        coefficients = [
            (integral_1 - lambda_1 * integral_0) / denominator,
            (-integral_1 + lambda_0 * integral_0) / denominator,
        ]
        # The few-step coefficient correction of the authors' implementation.
        if corrector:
            correction = torch.exp(scale * lambda_t) * (
                h / 2.0 - (scale * h - 1.0 + torch.exp(-scale * h)) / (scale**2 * h)
            )
        else:
            correction = (
                torch.exp(scale * lambda_t)
                * (h**2 / 2.0 - (scale * h - 1.0 + torch.exp(-scale * h)) / scale**2)
                / (lambda_prev - half_log_snr(time_history[-2]))
            )
        coefficients[0] = coefficients[0] + correction
        coefficients[1] = coefficients[1] - correction
    gradient = torch.zeros_like(x)
    factor = scale * t * torch.exp(-(tau**2) * lambda_t)
    for i, coefficient in enumerate(coefficients):
        gradient = gradient + factor * coefficient * models[-(i + 1)]
    noise_variance = 1.0 - torch.exp(-2.0 * tau**2 * h)
    noise_part = t * torch.sqrt(noise_variance.clamp_min(0.0)) * noise
    return torch.exp(-(tau**2) * h) * (t / time_history[-1]) * x + gradient + noise_part


if __name__ == "__main__":
    import asyncio
    import math

    from pydantic import TypeAdapter
    from rich import print

    from flow_control.fc2.samplers import Replay, Sampler, begin

    # Gaussian data N(mu, s^2) has the exact velocity below. Its ODE keeps the
    # standardized latent z, and the model's endpoint at sigma on that path
    # is mu + gain(sigma) * z, which is what the grid returns.
    mu, s = 0.5, 1.0

    async def velocity(row: Row, /, *, variant: str = "default") -> Tensor:
        x, sigma = row["noisy_latents"], row["sigma"]
        alpha = 1 - sigma
        x0 = mu + alpha * s**2 / (alpha**2 * s**2 + sigma**2) * (x - alpha * mu)
        return (x - x0) / sigma

    def gain(sigma: float) -> float:
        alpha = 1 - sigma
        return alpha * s**2 / math.sqrt(alpha**2 * s**2 + sigma**2)

    codec = TypeAdapter(Sampler)
    noise = torch.randn(1, 4096, 4, generator=torch.Generator().manual_seed(0))
    row = Row(noisy_latents=noise, image_size=(16, 32))

    # The grid it runs on: the head capped, the penultimate time halved, and
    # tau set by the target time.
    sampler = codec.validate_python(
        {"type": "sa", "steps": 4, "custom_sigmas": [1.0, 0.9, 0.5, 0.2, 0.0]}
    )
    assert isinstance(sampler, SaSampler)
    assert codec.validate_json(codec.dump_json(sampler)) == sampler
    assert sampler.sigmas(begin(row)) == [0.999, 0.9, 0.5, 0.25, 0.0]
    assert [sampler.tau(t) for t in (0.9, 0.5, 0.25)] == [0.4, 0.4, 0.0]
    assert sampler.extra_inputs == {"sampling_seed", "model_image_size", "tiling"}

    # Without noise it is a second-order ODE solver, and draws nothing.
    errors: list[float] = []
    for steps in (24, 48):
        ode = SaSampler(steps=steps, eta=0.0)
        assert "sampling_seed" not in ode.extra_inputs
        generator = torch.Generator().manual_seed(1)
        drawn = generator.get_state()
        state = asyncio.run(ode.start(velocity)(begin(row | {"generator": generator})))
        assert torch.equal(generator.get_state(), drawn)
        times = state["sigmas"]
        assert len(times) == steps + 1 and state["sigma"] == times[-1] == 0.0
        z = (noise - (1 - times[0]) * mu) / math.sqrt(
            (1 - times[0]) ** 2 * s**2 + times[0] ** 2
        )
        want = mu + gain(times[-2]) * z
        errors.append((state["noisy_latents"] - want).abs().max().item())
    assert errors[0] / errors[1] > 3.5 and errors[1] < 1e-2, errors

    # With noise each sample moves, the distribution stays, and no step is
    # recorded.
    replay = Replay()
    sde = SaSampler(steps=24)
    seeded = begin(row | {"sampling_seed": 2, "replay": replay})
    state = asyncio.run(sde.start(velocity)(seeded))
    final = state["noisy_latents"]
    ode = asyncio.run(SaSampler(steps=24, eta=0.0).start(velocity)(begin(row)))
    moved = (final - ode["noisy_latents"]).abs().mean().item()
    mean, std = final.mean().item(), final.std().item()
    want = gain(state["sigmas"][-2])
    assert moved > 0.3 and abs(mean - mu) < 0.025 and abs(std - want) < 0.03, (
        moved,
        mean,
        std,
    )
    assert not replay.steps
    try:
        asyncio.run(sde.start(velocity)(begin(row)))
    except ValueError as e:
        assert "needs sampling_seed" in str(e)
    else:
        raise AssertionError("a stochastic SA grid needs the call's generator")
    print(
        f"sa: ODE max error {errors}; SDE mean {mean:.3f}, std {std:.3f} of {want:.3f}"
    )
    print("[green]sa: adjusted grid, second-order ODE, SDE marginals[/green]")
