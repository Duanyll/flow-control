"""Batch estimators operate on small CPU columns in rank order."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Annotated, Literal

import torch
from pydantic import PositiveFloat, SerializeAsAny
from torch import Tensor

from flow_control.fc2.runtime import Config
from flow_control.utils.registry import Registry, RegistryUnion


@dataclass(frozen=True)
class RewardBatch:
    rewards: Tensor  # [rows, components], normalized and unweighted
    weights: Tensor  # [components]
    prompt_ids: Tensor  # [rows], one id per occurrence in the prompt plan
    fields: dict[str, Tensor]  # optional scalar columns, one value per row
    raw: Tensor | None = None  # [rows, components] as the scorers returned them

    @property
    def combined(self) -> Tensor:
        return (self.rewards * self.weights).sum(-1)


@dataclass(frozen=True)
class Advantages:
    """The advantage of every row, and the share of its loss each row
    contributes (None: all of it). An advantage of 0 still trains the row (a
    pull to the old policy under NFT); a loss weight of 0 does not."""

    values: Tensor
    loss_weights: Tensor | None = None

    def __post_init__(self) -> None:
        w = self.loss_weights
        if w is not None and w.shape != self.values.shape:
            raise ValueError(
                "Advantages.loss_weights must hold one value per row; got shape "
                f"{tuple(w.shape)} for {tuple(self.values.shape)} rows."
            )
        if w is not None and not ((w >= 0) & (w <= 1)).all():
            raise ValueError(
                "Advantages.loss_weights must lie in [0, 1]; got values in "
                f"[{w.min().item():.4g}, {w.max().item():.4g}]."
            )
        # Scalar clipping in GRPO can turn a NaN into the upper bound.
        active = self.values if w is None else self.values[w > 0]
        if not torch.isfinite(active).all():
            raise ValueError("Non-finite advantage on a row with positive loss weight")


class BaseAdvantageEstimator(Config, ABC):
    @property
    def fields(self) -> tuple[str, ...]:
        """Numeric scalar row fields to collect with the rewards, as float32."""
        return ()

    @abstractmethod
    def __call__(self, batch: RewardBatch) -> Advantages: ...


advantage_registry = Registry("fc2.advantage", base=BaseAdvantageEstimator)
AdvantageEstimator = SerializeAsAny[
    Annotated[BaseAdvantageEstimator, RegistryUnion(advantage_registry, "type")]
]


def _normalize(values: Tensor, eps: float) -> Tensor:
    return (values - values.mean(0)) / (values.std(0, correction=0) + eps)


def _per_prompt(
    values: Tensor, ids: Tensor, eps: float, global_std: bool = False
) -> Tensor:
    out = torch.empty_like(values)
    std = values.std(0, correction=0) + eps if global_std else None
    for key in ids.unique():
        mask = ids == key
        group = values[mask]
        out[mask] = (
            (group - group.mean(0)) / std if std is not None else _normalize(group, eps)
        )
    return out


@advantage_registry.register("per_prompt")
class PerPromptAdvantage(BaseAdvantageEstimator):
    """The combined reward centred within each prompt's group, over the std of
    the whole batch or, without `use_global_std`, of the group (GRPO)."""

    type: Literal["per_prompt"] = "per_prompt"
    use_global_std: bool = True
    eps: PositiveFloat = 1e-4

    def __call__(self, batch: RewardBatch) -> Advantages:
        return Advantages(
            _per_prompt(batch.combined, batch.prompt_ids, self.eps, self.use_global_std)
        )


@advantage_registry.register("global")
class GlobalAdvantage(BaseAdvantageEstimator):
    """The combined reward standardized over the batch, blind to prompts."""

    type: Literal["global"] = "global"
    eps: PositiveFloat = 1e-4

    def __call__(self, batch: RewardBatch) -> Advantages:
        return Advantages(_normalize(batch.combined, self.eps))


@advantage_registry.register("gdpo")
class GdpoAdvantage(BaseAdvantageEstimator):
    """Every component standardized within its prompt's group, combined by
    weight and standardized over the batch, so that no component with a large
    spread drowns the others."""

    type: Literal["gdpo"] = "gdpo"
    eps: PositiveFloat = 1e-4

    def __call__(self, batch: RewardBatch) -> Advantages:
        columns = _per_prompt(batch.rewards, batch.prompt_ids, self.eps)
        return Advantages(_normalize((columns * batch.weights).sum(-1), self.eps))


if __name__ == "__main__":
    from einops import rearrange, repeat
    from rich import print

    g = torch.Generator().manual_seed(42)
    G, K = 3, 4
    rewards = torch.randn(G * K, 3, generator=g)
    weights = torch.tensor([0.4, 0.3, 0.3])
    ids = repeat(torch.arange(G), "g -> (g k)", k=K)
    batch = RewardBatch(rewards, weights, ids, {})
    grouped = rearrange(batch.combined, "(g k) -> g k", k=K)
    centred = rearrange(grouped - grouped.mean(1, keepdim=True), "g k -> (g k)")

    # per_prompt: centred within the group, over the batch std or the group's own.
    std = batch.combined.std(correction=0) + 1e-4
    assert torch.allclose(PerPromptAdvantage()(batch).values, centred / std)
    own = PerPromptAdvantage(use_global_std=False)(batch).values
    group_std = repeat(grouped.std(1, correction=0) + 1e-4, "g -> (g k)", k=K)
    assert torch.allclose(own, centred / group_std)
    # Groups are found by id, not position.
    perm = torch.randperm(G * K, generator=g)
    shuffled = RewardBatch(rewards[perm], weights, ids[perm], {})
    assert torch.allclose(PerPromptAdvantage()(shuffled).values, centred[perm] / std)

    # global: standardized over the batch.
    values = GlobalAdvantage()(batch).values
    assert abs(values.mean()) < 1e-6 and abs(values.std(correction=0) - 1) < 1e-3

    # gdpo: blind to a component's per-group offset and scale, unlike per_prompt.
    gdpo = GdpoAdvantage(eps=1e-9)
    distorted = rewards.clone()
    distorted[:, 0] = 100 * rewards[:, 0] + repeat(
        torch.arange(G) * 7.0, "g -> (g k)", k=K
    )
    other = RewardBatch(distorted, weights, ids, {})
    assert torch.allclose(gdpo(other).values, gdpo(batch).values, atol=1e-5)
    assert not torch.allclose(
        PerPromptAdvantage(eps=1e-9)(other).values, gdpo(batch).values, atol=1e-2
    )

    # Loss weights hold one value in [0, 1] per row.
    kept = torch.ones(G * K)
    kept[0] = 0
    assert Advantages(values, kept).loss_weights is kept
    invalid = values.clone()
    invalid[0] = torch.nan
    Advantages(invalid, kept)  # The plan skips this row.
    for loss_weights in (None, torch.ones_like(kept)):
        try:
            Advantages(invalid, loss_weights)
        except ValueError as error:
            assert "Non-finite advantage" in str(error)
        else:
            raise AssertionError("NaN must not reach advantage clipping")
    for bad in (torch.ones(G * K - 1), torch.full((G * K,), 2.0)):
        try:
            Advantages(values, bad)
        except ValueError as error:
            print(f"[green]rejected:[/green] {error}")
        else:
            raise AssertionError(f"loss weights {bad} must be rejected")
    print("[green]advantage estimators: per_prompt, global, gdpo, loss weights[/green]")
