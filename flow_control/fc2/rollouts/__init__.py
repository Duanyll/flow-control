"""Rollout program contracts and advantage estimators. Programs register from
the modules in `BUILTINS`."""

from .advantage import (
    AdvantageEstimator,
    Advantages,
    BaseAdvantageEstimator,
    GdpoAdvantage,
    GlobalAdvantage,
    PerPromptAdvantage,
    RewardBatch,
    advantage_registry,
)
from .base import (
    BaseRolloutProgram,
    RolloutProgram,
    SampleOne,
    rollout_registry,
    rollout_seed,
)

BUILTINS = (
    "programs.pointwise",
    "programs.round_robin",
)
"""Implementation modules relative to this package, loaded by `register_builtins()`."""

__all__ = [
    "BUILTINS",
    "AdvantageEstimator",
    "Advantages",
    "BaseAdvantageEstimator",
    "BaseRolloutProgram",
    "GdpoAdvantage",
    "GlobalAdvantage",
    "PerPromptAdvantage",
    "RewardBatch",
    "RolloutProgram",
    "SampleOne",
    "advantage_registry",
    "rollout_registry",
    "rollout_seed",
]
