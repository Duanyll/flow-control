"""``flow-control seed``, and the stamp that lets ``launch.generate_dcp_seed`` reuse
a seed. Torch-free at module level: the launch parent reads stamps through it."""

import contextlib
import hashlib
import json
import os
from collections.abc import Sequence
from typing import ClassVar, Protocol

SEED_STAMP = ".seed-stamp.json"
"""Written into ``seed_checkpoint_dir`` after the seed: what it was built from and
the files it consists of."""


def _config_digest(config: dict, keys: Sequence[str]) -> str:
    inputs = {"launch.type": config["launch"]["type"]}
    inputs.update((key, config.get(key)) for key in keys)
    text = json.dumps(inputs, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _seed_files(seed_dir: str) -> dict[str, int]:
    return {
        entry.name: entry.stat().st_size
        for entry in os.scandir(seed_dir)
        if entry.is_file() and entry.name != SEED_STAMP
    }


def _write_stamp(seed_dir: str, keys: Sequence[str], digest: str) -> None:
    stamp = {"keys": list(keys), "config": digest, "files": _seed_files(seed_dir)}
    with open(os.path.join(seed_dir, SEED_STAMP), "w") as f:
        json.dump(stamp, f, indent=2)


class _Seeding(Protocol):
    seed_config_keys: ClassVar[tuple[str, ...]]

    def seed_checkpoint(self) -> None: ...


def _stamp_keys(trainer_cls: type[_Seeding]) -> tuple[str, ...]:
    """The trainer's ``seed_config_keys``; none when ``seed_checkpoint`` is overridden
    below the class that declared them, since the override may read other keys."""

    def owner(name: str) -> type:
        return next(cls for cls in trainer_cls.__mro__ if name in vars(cls))

    if not issubclass(owner("seed_config_keys"), owner("seed_checkpoint")):
        return ()
    return trainer_cls.seed_config_keys


def seed_is_current(seed_dir: str, config: dict) -> bool:
    """True when ``seed_dir`` holds, complete, a seed stamped with the same
    ``launch.type`` and ``seed_config_keys`` values as ``config`` (the raw dict)."""
    try:
        with open(os.path.join(seed_dir, SEED_STAMP)) as f:
            stamp = json.load(f)
        digest = _config_digest(config, stamp["keys"])
        return stamp["config"] == digest and stamp["files"] == _seed_files(seed_dir)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def run(config: dict) -> None:
    """Generate a seed checkpoint.

    Resolves the trainer from ``launch.type`` and calls its ``seed_checkpoint()``.
    The base trainer seeds a transformer adapter (the common case); trainers that
    train something else (e.g. the VAE trainer) override it. Plugin trainers are
    already registered by this point (cli loads ``imports`` before dispatching).
    """
    from flow_control.training import import_builtin_trainers
    from flow_control.training.mixins import trainer_registry

    import_builtin_trainers()
    launch_type = config.get("launch", {}).get("type", "")
    trainer_cls = trainer_registry.get(launch_type)
    if trainer_cls is None:
        raise ValueError(
            f"Unknown trainer type {launch_type!r}. Registered: "
            f"{sorted(trainer_registry.members())}. If it is a plugin trainer, add "
            "its module to the config's `imports`."
        )
    keys = _stamp_keys(trainer_cls)
    digest = _config_digest(config, keys)  # of the dict as loaded, before validation
    trainer = trainer_cls(**config)
    seed_dir = config.get("seed_checkpoint_dir")
    if seed_dir is not None:  # an interrupted rebuild must not look current
        with contextlib.suppress(FileNotFoundError):
            os.remove(os.path.join(seed_dir, SEED_STAMP))
    # The seed checkpoint holds the freshly initialized trainable weights (e.g. LoRA A),
    # drawn on the CPU here; seeding makes them a function of ``seed`` like the rest
    # of the run (rank 0 outside the launcher, so ``seed`` itself).
    trainer.set_seed()
    trainer.seed_checkpoint()
    if seed_dir is not None and keys:
        _write_stamp(seed_dir, keys, digest)


if __name__ == "__main__":
    import tempfile

    from rich import print

    config = {"launch": {"type": "nft"}, "seed": 4, "model": {"arch": "flux2"}}
    keys = ("model", "seed")
    with tempfile.TemporaryDirectory() as seed_dir:
        assert not seed_is_current(seed_dir, config)  # no stamp
        with open(os.path.join(seed_dir, ".metadata"), "wb") as f:
            f.write(b"meta")
        with open(os.path.join(seed_dir, "__0_0.distcp"), "wb") as f:
            f.write(b"\0" * 64)
        _write_stamp(seed_dir, keys, _config_digest(config, keys))
        assert seed_is_current(seed_dir, config)
        # Keys outside the stamp do not matter; a stamped key, the type or a file do.
        assert seed_is_current(seed_dir, {**config, "rollout": {"url": "x"}})
        assert not seed_is_current(seed_dir, {**config, "seed": 5})
        assert not seed_is_current(seed_dir, {**config, "launch": {"type": "grpo"}})
        os.remove(os.path.join(seed_dir, "__0_0.distcp"))  # reaped by a disk cleaner
        assert not seed_is_current(seed_dir, config)

    # An override of seed_checkpoint without its own keys writes no stamp.
    class Base:
        seed_config_keys: ClassVar[tuple[str, ...]] = ("model", "seed")

        def seed_checkpoint(self) -> None: ...

    class Override(Base):
        def seed_checkpoint(self) -> None: ...

    class Declared(Override):
        seed_config_keys: ClassVar[tuple[str, ...]] = ("vae", "seed")

    assert _stamp_keys(Base) == ("model", "seed")
    assert _stamp_keys(Override) == ()
    assert _stamp_keys(Declared) == ("vae", "seed")
    print("[green]seed stamp: reuse only for the same stamped config and files[/green]")
