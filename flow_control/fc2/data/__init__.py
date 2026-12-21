"""Data contracts. Sources and plans register from the modules in `BUILTINS`."""

from .plans.base import BasePlan, Plan, plan_registry
from .readers import BaseSource, Reader, Source, source_registry

BUILTINS = (
    "sources.inline",
    "sources.plain_directory",
    "sources.cache",
    "sources.raw_directory",
    "sources.csv",
    "sources.jsonl",
    "sources.lines",
    "sources.parquet",
    "sources.huggingface",
    "sources.compose",
    "plans.plain",
    "plans.balanced",
    "plans.packed",
    "plans.sorted",
    "plans.auto",
)
"""Implementation modules relative to this package, loaded by `register_builtins()`.
A source or plan that wraps others comes after them."""

__all__ = [
    "BUILTINS",
    "BasePlan",
    "BaseSource",
    "Plan",
    "Reader",
    "Source",
    "plan_registry",
    "source_registry",
]
