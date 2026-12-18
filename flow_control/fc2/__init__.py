"""FC2. Import builtins before validating a runtime from JSON."""

from .runtime import Runtime


def register_builtins() -> None:
    """Load application extensions outside the device and runtime packages."""
    from importlib import import_module

    for module in (
        "models",
        "llm",
        "processors",
        "data",
        "inference",
        "rewards",
        "rollouts",
        "training",
    ):
        import_module(f"{__name__}.{module}")
    Runtime.model_rebuild(force=True)


__all__ = ["Runtime", "register_builtins"]
