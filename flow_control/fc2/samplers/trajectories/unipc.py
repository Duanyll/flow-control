"""UniPC for flow matching: a multistep predictor and the UniC corrector."""

from typing import Literal

import torch
from torch import Tensor

from flow_control.fc2.runtime import Row

from ..base import Advance, Prediction, Velocity, sampler_registry
from ..predictions.model import ModelPrediction
from .dpm import half_log_snr
from .grid import BaseGrid


@sampler_registry.register("flow_unipc")
class FlowUniPcSampler(BaseGrid):
    """Deterministic UniPC (predict-x0, B(h)) for flow matching. The UniC
    corrector, which reuses the next step's model call, raises the order by one.

    The prediction sees the step's point with `step_index` and `step_count`
    but no `sigma_next`, as in `dpm`.
    """

    type: Literal["flow_unipc"] = "flow_unipc"
    prediction: Prediction = ModelPrediction()
    order: Literal[1, 2] = 2
    solver_type: Literal["bh1", "bh2"] = "bh2"
    """B(h) = h (bh1) or e^h - 1 (bh2). h is infinite at sigma 1, so a grid
    from pure noise with bh1 and the corrector ends in NaN, as in FC1."""
    use_corrector: bool = True
    lower_order_final: bool = True
    """Drop to first order on the last step. Without it a second-order step
    to sigma 0 divides by an infinite h and ends in inf, as in FC1."""

    def start(self, velocity: Velocity) -> Advance:
        predict = self.prediction.start(velocity)

        async def advance(row: Row) -> Row:
            # Endpoints at the samples before correction, and their sigmas.
            x0s: list[Tensor] = []
            sigmas: list[float] = []
            last_sample: Tensor | None = None
            last_order = 0

            async def step(point: Row) -> Tensor:
                nonlocal x0s, sigmas, last_sample, last_order
                x = point["noisy_latents"]
                sigma, end = point["sigma"], point["sigma_next"]
                v = await predict(point.without("sigma_next"))
                sigma_t = x.new_tensor(sigma)
                x0 = x - sigma_t * v
                sample = x
                if self.use_corrector and last_sample is not None:
                    sample = self._corrector(
                        x0,
                        sigma_t,
                        x0s,
                        [x.new_tensor(s) for s in sigmas],
                        last_sample,
                        last_order,
                    )
                x0s, sigmas = [*x0s, x0], [*sigmas, sigma]
                cap = self.order
                if self.lower_order_final:
                    cap = min(cap, self.steps - point["step_index"])
                order = min(cap, len(x0s))
                x = self._predictor(
                    sample,
                    sigma_t,
                    x.new_tensor(end),
                    x0s,
                    [x.new_tensor(s) for s in sigmas],
                    order,
                )
                x0s, sigmas = x0s[-self.order :], sigmas[-self.order :]
                last_sample, last_order = sample, order
                return x

            return await self.walk(row, lambda index: step)

        return advance

    def _b_h(self, hh: Tensor) -> Tensor:
        return torch.expm1(hh) if self.solver_type == "bh2" else hh

    def _predictor(
        self,
        sample: Tensor,
        sigma: Tensor,
        sigma_next: Tensor,
        x0s: list[Tensor],
        sigmas: list[Tensor],
        order: int,
    ) -> Tensor:
        m0 = x0s[-1]
        alpha_t = 1 - sigma_next
        lambda_s0 = half_log_snr(sigma)
        h = half_log_snr(sigma_next) - lambda_s0
        hh = -h
        x_t = sigma_next / sigma * sample - alpha_t * torch.expm1(hh) * m0
        if order == 2:  # the reference uses the simplified rhos_p = [0.5]
            rk = (half_log_snr(sigmas[-2]) - lambda_s0) / h
            x_t = x_t - alpha_t * self._b_h(hh) * (0.5 * ((x0s[-2] - m0) / rk))
        return x_t

    def _corrector(
        self,
        this_x0: Tensor,
        sigma: Tensor,
        x0s: list[Tensor],
        sigmas: list[Tensor],
        last_sample: Tensor,
        order: int,
    ) -> Tensor:
        """The sample at `sigma` again, from `last_sample` with the endpoint
        `this_x0` the model just gave at the uncorrected one."""
        m0 = x0s[-1]
        sigma_s0 = sigmas[-1]
        alpha_t = 1 - sigma
        lambda_s0 = half_log_snr(sigma_s0)
        h = half_log_snr(sigma) - lambda_s0
        rks: list[Tensor] = []
        d1s: list[Tensor] = []
        for i in range(1, order):
            rk = (half_log_snr(sigmas[-(i + 1)]) - lambda_s0) / h
            rks.append(rk)
            d1s.append((x0s[-(i + 1)] - m0) / rk)
        hh = -h
        h_phi_1 = torch.expm1(hh)
        b_h = self._b_h(hh)
        if order == 1:
            corr_res = torch.zeros_like(m0)
            rho_last = torch.tensor(0.5, device=m0.device, dtype=m0.dtype)
        else:
            rks_t = torch.stack([*rks, torch.ones_like(h)]).reshape(-1)
            r_mat = torch.stack([rks_t ** (i - 1) for i in range(1, order + 1)])
            b: list[Tensor] = []
            h_phi_k = h_phi_1 / hh - 1
            factorial_i = 1
            for i in range(1, order + 1):
                b.append(h_phi_k * factorial_i / b_h)
                factorial_i *= i + 1
                h_phi_k = h_phi_k / hh - 1 / factorial_i
            rhos_c = torch.linalg.solve(r_mat, torch.stack(b).reshape(-1))
            corr_res = torch.zeros_like(m0)
            for k in range(order - 1):
                corr_res = corr_res + rhos_c[k] * d1s[k]
            rho_last = rhos_c[-1]
        return (
            sigma / sigma_s0 * last_sample
            - alpha_t * h_phi_1 * m0
            - alpha_t * b_h * (corr_res + rho_last * (this_x0 - m0))
        )


if __name__ == "__main__":
    import asyncio

    from pydantic import TypeAdapter
    from rich import print

    from flow_control.fc2.samplers import Sampler, begin
    from flow_control.fc2.samplers.trajectories.grid import GridSampler

    # Gaussian data N(mu, s^2): exact velocity, and x(0) = mu + s * x(1).
    mu, s = 0.5, 1.0

    async def velocity(row: Row, /, *, variant: str = "default") -> Tensor:
        x, sigma = row["noisy_latents"], row["sigma"]
        alpha = 1 - sigma
        x0 = mu + alpha * s**2 / (alpha**2 * s**2 + sigma**2) * (x - alpha * mu)
        return (x - x0) / sigma

    codec = TypeAdapter(Sampler)
    noise = torch.randn(1, 64, 4, generator=torch.Generator().manual_seed(0))
    row = Row(noisy_latents=noise, image_size=(16, 32))

    def final(**fields: object) -> Tensor:
        settings = {"type": "flow_unipc", "steps": 6} | fields
        sampler = codec.validate_python(settings)
        assert isinstance(sampler, FlowUniPcSampler)
        assert codec.validate_json(codec.dump_json(sampler)) == sampler
        state = asyncio.run(sampler.start(velocity)(begin(row)))
        assert len(state["sigmas"]) == 7 and state["sigma"] == 0.0
        return state["noisy_latents"]

    # First order without the corrector is the Euler grid. Second order, and
    # the corrector on top, each at least halve the error.
    plain = final(order=1, use_corrector=False)
    euler = asyncio.run(GridSampler(steps=6).start(velocity)(begin(row)))
    torch.testing.assert_close(plain, euler["noisy_latents"])
    errors = [
        (x - mu - s * noise).abs().max().item()
        for x in (plain, final(use_corrector=False), final())
    ]
    assert errors[2] < errors[1] / 2 < errors[0] / 4, errors
    print(f"flow_unipc: max error {errors[0]:.2e} > {errors[1]:.2e} > {errors[2]:.2e}")
    print("[green]flow_unipc: Euler at first order, second order and UniC help[/green]")
