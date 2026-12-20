"""Diffusion NFT (arXiv:2509.16117): reconstruction under an implicit positive
and negative policy, blended by the advantage."""

from collections.abc import Mapping
from typing import Literal

from pydantic import NonNegativeFloat, PositiveFloat
from torch import Tensor

from flow_control.fc2.runtime import Row

from ..update import LossOutput
from .base import BaseObjective, objective_registry


@objective_registry.register("nft")
class NftObjective(BaseObjective):
    type: Literal["nft"] = "nft"
    old: str = "old"
    """The variant that samples and anchors both implicit policies."""
    ref: str = "ref"
    """The variant the KL term pulls towards."""
    beta: PositiveFloat = 1.0
    kl_beta: NonNegativeFloat = 0.01
    adv_clip_max: PositiveFloat = 5.0
    adv_mode: Literal["all", "positive_only", "negative_only", "binary"] = "all"

    def rollout_variant(self) -> str:
        return self.old

    def required_variants(self) -> tuple[str, ...]:
        return (self.old, self.ref) if self.kl_beta else (self.old,)

    def compute(
        self, point: Row, current: Tensor, aux: Mapping[str, Tensor]
    ) -> LossOutput:
        old = aux[self.old]

        # One row represents one candidate. Compute the adaptive L1 denominator
        # separately for each branch, without differentiating through the weight.
        def reconstruction(velocity: Tensor) -> Tensor:
            estimate = point["noisy_latents"] - point["sigma"] * velocity
            error = estimate - point["clean_latents"]
            weight = error.detach().abs().mean().clamp_min(1e-5)
            return (error.square() / weight).mean()

        beta = self.beta
        positive = reconstruction(beta * current + (1 - beta) * old)
        negative = reconstruction((1 + beta) * old - beta * current)
        adv = current.new_tensor(point["advantage"]).clamp(
            -self.adv_clip_max, self.adv_clip_max
        )
        if self.adv_mode == "positive_only":
            adv = adv.clamp_min(0)
        elif self.adv_mode == "negative_only":
            adv = adv.clamp_max(0)
        elif self.adv_mode == "binary":
            adv = adv.sign()
        r = adv / self.adv_clip_max / 2 + 0.5
        policy = self.adv_clip_max * (r * positive / beta + (1 - r) * negative / beta)
        kl = current.new_zeros(())
        if self.kl_beta:
            kl = (current - aux[self.ref]).square().mean()
        loss = policy + self.kl_beta * kl
        return LossOutput(
            loss,
            {
                "policy_loss": policy.detach(),
                "kl_loss": kl.detach(),
                "item_loss": loss.detach(),
                "old_deviate": (current - old).square().mean().detach(),
            },
        )


if __name__ == "__main__":
    import torch
    from rich import print

    rng = torch.Generator().manual_seed(0)
    x0, noise, old, ref = (torch.randn(1, 6, 4, generator=rng) for _ in range(4))
    current = torch.randn(1, 6, 4, generator=rng, requires_grad=True)
    point = Row(
        clean_latents=x0,
        noise=noise,
        sigma=0.7,
        noisy_latents=0.3 * x0 + 0.7 * noise,
        advantage=1.5,
    )
    objective = NftObjective()
    assert objective.required_variants() == ("old", "ref")
    out = objective.compute(point, current, {"old": old, "ref": ref})
    (grad,) = torch.autograd.grad(out.loss, current)
    assert grad.abs().sum() > 0
    assert all(m.ndim == 0 and not m.requires_grad for m in out.metrics.values())
    # At advantage 0 with beta 1 the two branches mirror each other around the
    # old policy. The loss still pulls the policy back to it.
    zero = NftObjective(kl_beta=0).compute(
        point | {"advantage": 0.0}, current, {"old": old}
    )
    assert NftObjective(kl_beta=0).required_variants() == ("old",)
    (pull,) = torch.autograd.grad(zero.loss, current)
    assert pull.abs().sum() > 0 and zero.metrics["kl_loss"] == 0
    print(
        "[green]nft objective: graph on the current velocity, detached metrics[/green]"
    )
