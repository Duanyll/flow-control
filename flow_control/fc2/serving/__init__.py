"""Long-running entries that answer requests. Entries register from the modules
in `BUILTINS`."""

BUILTINS = ("rewards",)
"""Implementation modules relative to this package, loaded by `register_builtins()`."""

__all__ = ["BUILTINS"]
