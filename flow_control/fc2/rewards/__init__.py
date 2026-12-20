"""Reward contracts. Implementations register from the modules in `BUILTINS`."""

from .base import (
    ActorScorer,
    BaseJudge,
    BaseScorer,
    Judge,
    RequestRecorder,
    RewardModel,
    Scorer,
    Scorers,
    component_labels,
    component_weights,
    judge_registry,
    recorded,
    reward_requests,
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
    "RequestRecorder",
    "RewardModel",
    "Scorer",
    "Scorers",
    "component_labels",
    "component_weights",
    "judge_registry",
    "normalize_registry",
    "recorded",
    "reward_requests",
    "score_all",
    "scorer_registry",
]
