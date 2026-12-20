"""Sampling contracts. Implementations register from the modules in `BUILTINS`."""

from .base import (
    STEP_KEYS,
    Advance,
    BasePrediction,
    BaseSampler,
    BaseTransition,
    Predict,
    Prediction,
    Program,
    Replay,
    Sampler,
    Transition,
    Velocity,
    begin,
    prediction_registry,
    randn,
    sampler_registry,
    transition_registry,
)
from .shift import BaseShift, Shift, shift_registry

BUILTINS = (
    "predictions.model",
    "predictions.cfg",
    "predictions.momentum",
    "predictions.tiled",
    "transitions.euler",
    "transitions.ddim",
    "transitions.cps",
    "transitions.dance",
    "transitions.flash",
    "transitions.differential",
    "trajectories.grid",
    "trajectories.window",
    "trajectories.sequential",
    "trajectories.dpm",
    "trajectories.sa",
    "trajectories.unipc",
)
"""Implementation modules relative to this package, loaded by `register_builtins()`.
Predictions come before the transitions that default to them, transitions
before trajectories."""

__all__ = [
    "BUILTINS",
    "STEP_KEYS",
    "Advance",
    "BasePrediction",
    "BaseSampler",
    "BaseShift",
    "BaseTransition",
    "Predict",
    "Prediction",
    "Program",
    "Replay",
    "Sampler",
    "Shift",
    "Transition",
    "Velocity",
    "begin",
    "prediction_registry",
    "randn",
    "sampler_registry",
    "shift_registry",
    "transition_registry",
]
