"""RAM (Reinforce Adjoint Matching, arXiv:2605.10759): regress the policy onto
a closed-form target from KL-regularized optimal control."""

from collections.abc import Mapping
from typing import Literal

from pydantic import PositiveFloat
from torch import Tensor

from flow_control.fc2.runtime import Row

from ..update import LossOutput
from .base import BaseObjective, objective_registry


@objective_registry.register("ram")
class RamObjective(BaseObjective):
    """`target = v_ref + m * A * ((noise - x0) - v_old)`, loss `|v - target|^2`.

    There is no explicit KL term: the `v_ref` anchor and the reward scale `m`
    regularize. `|m * A| > 1` extrapolates past the sample's velocity by design.
    """

    type: Literal["ram"] = "ram"
    old: str = "old"
    """The lagged policy that samples and supplies `v_old`."""
    ref: str = "ref"
    """The frozen base the target is anchored to."""
    reward_multiplier: float = 100.0
    """`m`. Doubles as the implicit KL knob: a larger `m` regularizes less."""
    adv_clip_max: PositiveFloat | None = None
    """Symmetric advantage clip. The reference does not clip."""

    def rollout_variant(self) -> str:
        return self.old

    def required_variants(self) -> tuple[str, ...]:
        return (self.old, self.ref)

    def compute(
        self, point: Row, current: Tensor, aux: Mapping[str, Tensor]
    ) -> LossOutput:
        ref = aux[self.ref]
        adv = current.new_tensor(point["advantage"])
        if self.adv_clip_max is not None:
            adv = adv.clamp(-self.adv_clip_max, self.adv_clip_max)
        direction = point["noise"] - point["clean_latents"]
        target = ref + self.reward_multiplier * adv * (direction - aux[self.old])
        loss = (current - target).square().mean()
        return LossOutput(
            loss,
            {
                "item_loss": loss.detach(),
                "target_norm": target.square().mean(),
                "base_deviate": (current - ref).square().mean().detach(),
            },
        )


if __name__ == "__main__":
    import torch
    from rich import print

    rng = torch.Generator().manual_seed(0)
    x0, noise, old, ref = (torch.randn(1, 6, 4, generator=rng) for _ in range(4))
    current = torch.randn(1, 6, 4, generator=rng, requires_grad=True)
    point = Row(clean_latents=x0, noise=noise, sigma=0.7, advantage=1.5)
    objective = RamObjective(reward_multiplier=10.0)
    assert objective.required_variants() == ("old", "ref")
    out = objective.compute(point, current, {"old": old, "ref": ref})
    (grad,) = torch.autograd.grad(out.loss, current)
    # The loss is a plain regression onto the target: its gradient is
    # 2 / N * (v - target), whatever the advantage scale.
    target = ref + 10.0 * 1.5 * (noise - x0 - old)
    torch.testing.assert_close(grad, 2 / current.numel() * (current - target))
    assert all(m.ndim == 0 and not m.requires_grad for m in out.metrics.values())
    # At advantage 0 the target is the reference velocity.
    zero = objective.compute(
        point | {"advantage": 0.0}, current, {"old": old, "ref": ref}
    )
    torch.testing.assert_close(zero.metrics["item_loss"], zero.metrics["base_deviate"])
    clipped = RamObjective(adv_clip_max=1.0).compute(
        point | {"advantage": -7.0}, current, {"old": old, "ref": ref}
    )
    unclipped = RamObjective().compute(
        point | {"advantage": -1.0}, current, {"old": old, "ref": ref}
    )
    torch.testing.assert_close(clipped.loss, unclipped.loss)
    print("[green]ram objective: regression onto the signed target[/green]")
