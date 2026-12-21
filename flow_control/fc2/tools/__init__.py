"""Offline conversion jobs, run as entries on CPU. Entries register from the
modules in `BUILTINS`."""

BUILTINS = ("lora",)
"""Implementation modules relative to this package, loaded by `register_builtins()`."""

__all__ = ["BUILTINS"]
