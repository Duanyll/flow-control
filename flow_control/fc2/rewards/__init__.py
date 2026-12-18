"""Per-candidate reward components and pairwise preferences."""

from .base import (
    ActorScorer,
    BaseJudge,
    BaseScorer,
    ImageReward,
    Judge,
    Scorer,
    Scorers,
    judge_registry,
    scorer_registry,
)
from .brightness import BrightnessReward
from .vision import VisionJudge, VisionScorer

__all__ = [
    "ActorScorer",
    "BaseJudge",
    "BaseScorer",
    "BrightnessReward",
    "ImageReward",
    "Judge",
    "Scorer",
    "Scorers",
    "VisionJudge",
    "VisionScorer",
    "judge_registry",
    "scorer_registry",
]
