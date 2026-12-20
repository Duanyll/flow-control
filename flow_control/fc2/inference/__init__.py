"""Generation contracts. Entries register from the modules in `BUILTINS`."""

from .generation import Generation

BUILTINS = ("batch",)
"""Implementation modules relative to this package, loaded by `register_builtins()`."""

__all__ = ["BUILTINS", "Generation"]
