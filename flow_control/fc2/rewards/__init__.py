"""Reward contracts. Implementations register from the modules in `BUILTINS`."""

from .base import (
    ActorScorer,
    BaseJudge,
    BaseScorer,
    Judge,
    RewardModel,
    Scorer,
    Scorers,
    component_labels,
    component_weights,
    judge_registry,
    score_all,
    scorer_registry,
)
from .normalize import BaseNormalize, Normalize, normalize_registry

BUILTINS = (
    "scorers.brightness",
    "scorers.vision",
    "scorers.unified_reward",
    "scorers.rational_rewards",
    "scorers.clip_score",
    "scorers.clip_image_similarity",
    "scorers.pickscore",
    "scorers.aesthetic",
    "scorers.geneval.actor",
    "scorers.hpsv2",
    "scorers.image_reward",
    "scorers.iqa",
    "scorers.ocr",
)
"""Implementation modules relative to this package, loaded by `register_builtins()`."""

__all__ = [
    "BUILTINS",
    "ActorScorer",
    "BaseJudge",
    "BaseNormalize",
    "BaseScorer",
    "Judge",
    "Normalize",
    "RewardModel",
    "Scorer",
    "Scorers",
    "component_labels",
    "component_weights",
    "judge_registry",
    "normalize_registry",
    "score_all",
    "scorer_registry",
]
