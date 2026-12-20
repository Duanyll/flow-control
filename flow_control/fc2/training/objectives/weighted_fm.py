"""Reward-weighted flow matching: reward SFT on the current policy's own
rollouts. Use it as the `objective` of any endpoint dynamics."""

from collections.abc import Mapping
from typing import Literal

from torch import Tensor

from flow_control.fc2.runtime import Row

from ..update import LossOutput
from .base import BaseObjective, objective_registry


@objective_registry.register("weighted_fm")
class WeightedFlowMatchingObjective(BaseObjective):
    """`w(A) * |v - (noise - x0)|^2`. With `eta < 0` it is the Signed RF
    negative branch, reward SFT under `-eta * R`."""

    type: Literal["weighted_fm"] = "weighted_fm"
    eta: float = 1.0
    """Temperature on the advantage. A negative one pushes away from reward."""
    weight: Literal["exp", "linear"] = "exp"
    """`exp`: `w = exp(eta * A)`. `linear`: `w = max(1 + eta * A, 0)`."""

    def rollout_variant(self) -> str:
        return "default"

    def required_variants(self) -> tuple[str, ...]:
        return ()

    def compute(
        self, point: Row, current: Tensor, aux: Mapping[str, Tensor]
    ) -> LossOutput:
        scaled = self.eta * current.new_tensor(point["advantage"])
        weight = scaled.exp() if self.weight == "exp" else (1 + scaled).clamp_min(0)
        target = point["noise"] - point["clean_latents"]
        mse = (current - target).square().mean()
        loss = weight * mse
        return LossOutput(
            loss,
            {"item_loss": loss.detach(), "fm_loss": mse.detach(), "weight": weight},
        )


if __name__ == "__main__":
    import torch
    from rich import print

    rng = torch.Generator().manual_seed(0)
    x0, noise = (torch.randn(1, 6, 4, generator=rng) for _ in range(2))
    current = torch.randn(1, 6, 4, generator=rng, requires_grad=True)
    point = Row(clean_latents=x0, noise=noise, sigma=0.7, advantage=1.5)
    for objective, weight in (
        (WeightedFlowMatchingObjective(), torch.tensor(1.5).exp()),
        (WeightedFlowMatchingObjective(eta=-0.5, weight="linear"), torch.tensor(0.25)),
        (WeightedFlowMatchingObjective(eta=-1.0, weight="linear"), torch.tensor(0.0)),
    ):
        out = objective.compute(point, current, {})
        (grad,) = torch.autograd.grad(out.loss, current)
        expected = weight * 2 / current.numel() * (current - (noise - x0))
        torch.testing.assert_close(grad, expected)
        torch.testing.assert_close(out.metrics["weight"], weight)
        assert all(m.ndim == 0 and not m.requires_grad for m in out.metrics.values())
    print("[green]weighted_fm objective: advantage-weighted flow matching[/green]")
