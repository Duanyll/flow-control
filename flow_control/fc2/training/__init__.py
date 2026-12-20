"""Training contracts. Entries, dynamics and objectives register from the
modules in `BUILTINS`."""

from .checkpoint import Checkpoint
from .update import LossOutput, Microbatch, Update, optimize, weighted_sum

BUILTINS = (
    "objectives.nft",
    "dynamics.endpoint",
    "dynamics.nft",
    "dynamics.grpo",
    "entries.steps",
    "entries.bulk",
    "entries.lookahead",
)
"""Implementation modules relative to this package, loaded by `register_builtins()`.
Objectives come before the dynamics that default to them, dynamics before entries."""

__all__ = [
    "BUILTINS",
    "Checkpoint",
    "LossOutput",
    "Microbatch",
    "Update",
    "optimize",
    "weighted_sum",
]
