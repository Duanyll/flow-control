"""FC2. Import builtins before validating a runtime from JSON."""

from .runtime import Runtime


def register_builtins() -> None:
    """Load application extensions outside the device and runtime packages.

    Packages load in dependency order. A package that keeps its contracts
    apart from its implementations lists the latter in `BUILTINS`, relative to
    itself and in dependency order. A new implementation adds one line there.
    """
    from importlib import import_module

    for name in (
        "observability",
        "samplers",
        "models",
        "llm",
        "processors",
        "data",
        "rewards",
        "inference",
        "rollouts",
        "training",
        "entries",
        "serving",
        "tools",
    ):
        package = import_module(f"{__name__}.{name}")
        for module in getattr(package, "BUILTINS", ()):
            import_module(f"{package.__name__}.{module}")
    Runtime.model_rebuild(force=True)


__all__ = ["Runtime", "register_builtins"]
