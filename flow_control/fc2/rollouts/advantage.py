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
    rewards: Tensor  # [rows, components]
    weights: Tensor  # [components]
    prompt_ids: Tensor  # [rows], one id per occurrence in the prompt plan
    fields: dict[str, Tensor]  # optional scalar columns, one value per row
    raw: Tensor | None = None  # [rows, components] as the scorers returned them

    @property
    def combined(self) -> Tensor:
        return (self.rewards * self.weights).sum(-1)


@dataclass(frozen=True)
class Advantages:
    values: Tensor
    loss_weights: Tensor | None = None

    def __post_init__(self) -> None:
        if self.loss_weights is not None:
            w = self.loss_weights
            if w.shape != self.values.shape or not ((w >= 0) & (w <= 1)).all():
                raise ValueError("Expected one loss weight in [0, 1] per advantage")


class BaseAdvantageEstimator(Config, ABC):
    @property
    def fields(self) -> tuple[str, ...]:
        """Additional numeric row fields to collect with the rewards."""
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
    type: Literal["per_prompt"] = "per_prompt"
    use_global_std: bool = True
    eps: PositiveFloat = 1e-4

    def __call__(self, batch: RewardBatch) -> Advantages:
        return Advantages(
            _per_prompt(batch.combined, batch.prompt_ids, self.eps, self.use_global_std)
        )


@advantage_registry.register("global")
class GlobalAdvantage(BaseAdvantageEstimator):
    type: Literal["global"] = "global"
    eps: PositiveFloat = 1e-4

    def __call__(self, batch: RewardBatch) -> Advantages:
        return Advantages(_normalize(batch.combined, self.eps))


@advantage_registry.register("gdpo")
class GdpoAdvantage(BaseAdvantageEstimator):
    type: Literal["gdpo"] = "gdpo"
    eps: PositiveFloat = 1e-4

    def __call__(self, batch: RewardBatch) -> Advantages:
        columns = _per_prompt(batch.rewards, batch.prompt_ids, self.eps)
        return Advantages(_normalize((columns * batch.weights).sum(-1), self.eps))
