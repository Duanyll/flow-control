"""Offline jobs that are not training or generation. Entries register from the
modules in `BUILTINS`."""

BUILTINS = ("preprocess", "pack")
"""Implementation modules relative to this package, loaded by `register_builtins()`."""

__all__ = ["BUILTINS"]
