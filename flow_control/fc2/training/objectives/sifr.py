"""SIFR (Stable Signed Flow Reinforcement, arXiv:2611.09175): a signed
flow-matching term and a priced drift penalty to the rollout policy."""

from collections.abc import Mapping
from typing import Literal

from pydantic import NonNegativeFloat
from torch import Tensor

from flow_control.fc2.runtime import Row

from ..update import LossOutput
from .base import BaseObjective, objective_registry


@objective_registry.register("sifr")
class SifrObjective(BaseObjective):
    """`A * |v - (noise - x0)|^2 + price * |v - v_old|^2 + base_price * |v - v_base|^2`.

    A positive advantage reinforces the sample and a negative one unfits it.
    Every squared norm is a mean over the latent elements. `price` is the
    multiplier `SifrDynamics` carries in its state, one value per prompt batch.

    `v_old` follows the policy batch by batch, so it cannot pull back a policy
    whose whole group has slid to one output: identical members get zero
    advantage. The last term is a trust region to weights that do not move, at
    a fixed coefficient.
    """

    type: Literal["sifr"] = "sifr"
    old: str = "old"
    """The round-start policy: it samples and anchors the priced drift."""
    base: str = "base"
    """The frozen weights of the `base_price` trust region."""
    base_price: NonNegativeFloat = 0.0
    """Coefficient of the trust region to `base`, which costs one more
    forward per training row. 0 drops the term and the forward."""

    def rollout_variant(self) -> str:
        return self.old

    def required_variants(self) -> tuple[str, ...]:
        return (self.old, self.base) if self.base_price > 0 else (self.old,)

    def compute(
        self, point: Row, current: Tensor, aux: Mapping[str, Tensor]
    ) -> LossOutput:
        price = point["state"].get("price")
        if price is None:
            raise RuntimeError(
                "The sifr objective reads its price from the state its dynamics "
                "carries between prompt batches, and this state has none. Train "
                "it with dynamics type 'sifr'."
            )
        old = aux[self.old]
        target = point["noise"] - point["clean_latents"]
        reward_term = (current - target).square().mean()
        drift = (current - old).square().mean()
        loss = current.new_tensor(point["advantage"]) * reward_term + price * drift
        metrics = {
            "reward_term": reward_term.detach(),
            "drift": drift.detach(),
            "calib": (target - old).square().mean(),
        }
        if self.base_price > 0:
            base = aux[self.base]
            drift_base = (current - base).square().mean()
            loss = loss + self.base_price * drift_base
            metrics["drift_base"] = drift_base.detach()
            metrics["calib_base"] = (target - base).square().mean()
        metrics["item_loss"] = loss.detach()
        return LossOutput(loss, metrics)


if __name__ == "__main__":
    import torch
    from rich import print

    rng = torch.Generator().manual_seed(0)
    x0, noise, old, base = (torch.randn(1, 6, 4, generator=rng) for _ in range(4))
    current = torch.randn(1, 6, 4, generator=rng, requires_grad=True)
    price, advantage = 3e-3, -1.5
    point = Row(
        clean_latents=x0,
        noise=noise,
        sigma=0.7,
        noisy_latents=0.3 * x0 + 0.7 * noise,
        advantage=advantage,
        state={"price": price},
    )
    target = noise - x0
    objective = SifrObjective()
    assert objective.rollout_variant() == "old"
    assert objective.required_variants() == ("old",)

    # The signed form has the gradient of its detached form
    #   price * | v - sg[v_old + (A / price) * (target - v)] |^2
    out = objective.compute(point, current, {"old": old})
    (signed,) = torch.autograd.grad(out.loss, current)
    moved = (old + (advantage / price) * (target - current)).detach()
    (detached,) = torch.autograd.grad(
        price * (current - moved).square().mean(), current
    )
    torch.testing.assert_close(signed, detached, rtol=0, atol=1e-6)
    assert out.loss.ndim == 0 and out.loss.requires_grad
    assert all(m.ndim == 0 and not m.requires_grad for m in out.metrics.values())
    assert set(out.metrics) == {"reward_term", "drift", "calib", "item_loss"}

    # With the base trust region the gradient is the sum of the three terms'
    # 2 / N * (A * (v - target) + price * (v - v_old) + base_price * (v - v_base)),
    # and the logged drift_base is the priced term.
    with_base = SifrObjective(base_price=0.5)
    assert with_base.required_variants() == ("old", "base")
    out_base = with_base.compute(point, current, {"old": old, "base": base})
    (grad,) = torch.autograd.grad(out_base.loss, current)
    closed_form = (2 / current.numel()) * (
        advantage * (current - target)
        + price * (current - old)
        + 0.5 * (current - base)
    )
    torch.testing.assert_close(grad, closed_form.detach(), rtol=0, atol=1e-6)
    torch.testing.assert_close(
        out_base.loss, out.loss + 0.5 * out_base.metrics["drift_base"]
    )
    assert set(out_base.metrics) == set(out.metrics) | {"drift_base", "calib_base"}

    # A state without a price is another dynamics, not a price of zero.
    try:
        objective.compute(point | {"state": {}}, current, {"old": old})
    except RuntimeError as error:
        print(f"no price: {error}")
    else:
        raise AssertionError("a state without a price must raise")
    print("[green]sifr objective: signed and detached forms share a gradient[/green]")
