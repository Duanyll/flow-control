"""Run identity and the events a run records. Sinks register from the modules
in `BUILTINS`."""

BUILTINS = ("run", "profile", "trackio")
"""Implementation modules relative to this package, loaded by `register_builtins()`."""

__all__ = ["BUILTINS"]
