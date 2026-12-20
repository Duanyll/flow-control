"""AWM (Advantage Weighted Matching, arXiv:2509.25050): a clipped policy
gradient whose log-likelihood is the weighted flow-matching loss."""

from collections.abc import Mapping
from typing import Literal

import torch
from pydantic import NonNegativeFloat, PositiveFloat
from torch import Tensor

from flow_control.fc2.runtime import Row

from ..update import LossOutput
from .base import BaseObjective, objective_registry

type AwmKlWeighting = Literal["uniform", "elbo"]


@objective_registry.register("awm")
class AwmObjective(BaseObjective):
    """`log p = -w(t) * |v - (noise - x0)|^2`, `ratio = exp(log p - sg[log p_old])`,

    `loss = max(-A * ratio, -A * clip(ratio, 1 - eps, 1 + eps))
    + beta * KL(v, v_ref) + ema_beta * KL(v, v_old)`.

    On policy `log p_old` is `sg[log p]`: the ratio is 1 and its gradient the
    advantage-weighted flow-matching gradient. Off policy the `old` variant
    samples the endpoints and supplies `log p_old`.
    """

    type: Literal["awm"] = "awm"
    old: str = "old"
    """The lagged policy: the TRPO-style KL target, and the sampler and
    ratio denominator off policy."""
    ref: str = "ref"
    """The frozen base the KL term pulls towards."""
    beta: NonNegativeFloat = 0.001
    """KL-to-reference coefficient."""
    ema_beta: NonNegativeFloat = 1.0
    """KL-to-`old` coefficient. 0 disables the term."""
    adv_clip_max: PositiveFloat = 5.0
    advantage_max: float = 1.0
    """The advantage is clipped to `adv_clip_max`, then rescaled so that its
    magnitude is at most `advantage_max`."""
    clip_range: float = 1.0
    """PPO ratio clip. The reference's 1.0 leaves it effectively unclipped."""
    weighting: Literal["uniform", "t", "t2", "huber", "ghuber"] = "ghuber"
    """`w(t)` of the log-likelihood. `ghuber` is the reference default, the
    paper reports `uniform` works best."""
    ghuber_power: PositiveFloat = 0.25
    kl_weight: AwmKlWeighting = "uniform"
    kl_ema_weight: AwmKlWeighting = "uniform"
    off_policy: bool = False
    """Sample the endpoints and the ratio denominator from `old` instead of
    the current policy."""

    def rollout_variant(self) -> str:
        return self.old if self.off_policy else "default"

    def required_variants(self) -> tuple[str, ...]:
        needed = (
            (self.old, self.ema_beta > 0 or self.off_policy),
            (self.ref, self.beta > 0),
        )
        return tuple(name for name, used in needed if used)

    def log_prob(self, velocity: Tensor, target: Tensor, t: Tensor) -> Tensor:
        """The weighted flow-matching log-likelihood surrogate of one point."""
        mse = (velocity - target).square().mean()
        eps = 1e-10
        if self.weighting == "uniform":
            return -mse
        if self.weighting == "t":
            return -mse * t
        if self.weighting == "t2":
            return -mse * t**2
        if self.weighting == "huber":
            return -(torch.sqrt(mse + eps) - 1e-5) * t
        p = self.ghuber_power
        return -((mse + eps).pow(p) - mse.new_tensor(eps).pow(p)) * t / p

    @staticmethod
    def kl(velocity: Tensor, other: Tensor, t: Tensor, mode: AwmKlWeighting) -> Tensor:
        diff = (velocity - other).square().mean()
        if mode == "elbo":
            std = torch.sqrt(t / (1 - t.clamp(0, 0.99))) * 0.7
            diff = diff / (2 * std**2)
        return diff

    def compute(
        self, point: Row, current: Tensor, aux: Mapping[str, Tensor]
    ) -> LossOutput:
        target = point["noise"] - point["clean_latents"]
        t = current.new_tensor(point["sigma"])
        log_prob = self.log_prob(current, target, t)
        if self.off_policy:
            old_log_prob = self.log_prob(aux[self.old], target, t)
        else:
            old_log_prob = log_prob.detach()
        ratio = (log_prob - old_log_prob).exp()
        adv = current.new_tensor(point["advantage"])
        adv = adv.clamp(-self.adv_clip_max, self.adv_clip_max)
        adv = adv / self.adv_clip_max * self.advantage_max
        clipped = ratio.clamp(1 - self.clip_range, 1 + self.clip_range)
        policy = torch.maximum(-adv * ratio, -adv * clipped)
        kl = ema_kl = current.new_zeros(())
        if self.beta:
            kl = self.kl(current, aux[self.ref], t, self.kl_weight)
        if self.ema_beta:
            ema_kl = self.kl(current, aux[self.old], t, self.kl_ema_weight)
        loss = policy + self.beta * kl + self.ema_beta * ema_kl
        return LossOutput(
            loss,
            {
                "policy_loss": policy.detach(),
                "kl_loss": kl.detach(),
                "ema_kl_loss": ema_kl.detach(),
                "item_loss": loss.detach(),
                "ratio_mean": ratio.detach(),
                "clipfrac": ((ratio.detach() - 1).abs() > self.clip_range).float(),
            },
        )


if __name__ == "__main__":
    from rich import print

    rng = torch.Generator().manual_seed(0)
    x0, noise, old, ref = (torch.randn(1, 6, 4, generator=rng) for _ in range(4))
    current = torch.randn(1, 6, 4, generator=rng, requires_grad=True)
    point = Row(clean_latents=x0, noise=noise, sigma=0.7, advantage=1.5)
    aux = {"old": old, "ref": ref}
    assert AwmObjective().required_variants() == ("old", "ref")
    assert AwmObjective().rollout_variant() == "default"
    assert AwmObjective(beta=0, ema_beta=0).required_variants() == ()
    off = AwmObjective(beta=0, ema_beta=0, off_policy=True)
    assert off.required_variants() == ("old",) and off.rollout_variant() == "old"
    # On policy with uniform weighting the gradient is the advantage-weighted
    # flow-matching gradient plus both KL pulls.
    n = current.numel()
    objective = AwmObjective(beta=0.01, ema_beta=0.5, weighting="uniform")
    out = objective.compute(point, current, aux)
    (grad,) = torch.autograd.grad(out.loss, current)
    expected = (
        1.5 / 5 * 2 / n * (current - (noise - x0))
        + 0.01 * 2 / n * (current - ref)
        + 0.5 * 2 / n * (current - old)
    )
    torch.testing.assert_close(grad, expected)
    assert out.metrics["ratio_mean"] == 1 and out.metrics["clipfrac"] == 0
    assert all(m.ndim == 0 and not m.requires_grad for m in out.metrics.values())
    # Off policy the ratio compares the current likelihood with old's.
    away = off.compute(point, current, aux)
    assert away.metrics["ratio_mean"] != 1 and away.metrics["kl_loss"] == 0
    print("[green]awm objective: weighted flow matching under a clipped ratio[/green]")
