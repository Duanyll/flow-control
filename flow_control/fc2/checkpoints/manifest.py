"""The snapshots of a checkpoint root and which of them a run resumes.

A root holds one DCP directory per snapshot: the rolling slots `a` and `b`,
archival `step_<7 digits>` and final `step_<7 digits>_final`. Each carries its
own `header.json` (plan, step, named state, variants) and is committed by
`.metadata`, which DCP writes last. `latest.json` copies the header of the
rolling or archival snapshot that was committed last and names it in `slot`.
"""

import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, NamedTuple

import torch.distributed as dist

from flow_control.fc2.runtime import current
from flow_control.utils.logging import get_logger

logger = get_logger(__name__)

LATEST = "latest.json"
HEADER = "header.json"
_COMMITTED = ".metadata"
_NAME = re.compile(r"^(?:[ab]|step_(\d+)(_final)?)$")

type Tier = Literal["rolling", "archival", "final"]
_TIERS: tuple[Tier, ...] = ("rolling", "archival", "final")


class Snapshot(NamedTuple):
    step: int
    tier: Tier
    directory: Path


def check_plan(path: Path, state: dict[str, Any], expected: dict[str, Any]) -> None:
    """A snapshot resumes only the plan it was taken under."""
    for key, value in expected.items():
        if key not in state:
            raise ValueError(
                f"Cannot resume {path}: missing {key!r} in checkpoint plan"
            )
        if state[key] != value:
            raise ValueError(
                f"Cannot resume {path}: {key} changed from {state[key]} to {value}"
            )


def _write(path: Path, value: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value))
    tmp.replace(path)


def write_header(directory: Path, header: dict[str, Any]) -> None:
    """Describe the snapshot being written to `directory`. The coordinator
    only, before `.metadata` commits the directory."""
    _write(directory / HEADER, header)


def header(directory: Path) -> dict[str, Any]:
    """The header of the committed snapshot in `directory`. Blocking."""
    if not (directory / _COMMITTED).is_file():
        raise FileNotFoundError(f"No committed snapshot in {directory}")
    return json.loads((directory / HEADER).read_text())


def snapshots(root: Path) -> list[Snapshot]:
    """The committed snapshots of `root`, oldest step first; of one step the
    rolling, the archival, then the final one. Blocking."""
    found: list[Snapshot] = []
    for directory in root.iterdir() if root.is_dir() else ():
        match = _NAME.match(directory.name)
        if match is None or not (directory / _COMMITTED).is_file():
            continue
        if match[1] is None:
            step = json.loads((directory / HEADER).read_text())["step"]
            found.append(Snapshot(step, "rolling", directory))
        else:
            tier = "final" if match[2] else "archival"
            found.append(Snapshot(int(match[1]), tier, directory))
    return sorted(found, key=lambda s: (s.step, _TIERS.index(s.tier)))


def _named(root: Path) -> str | None:
    path = root / LATEST
    if not path.exists():
        return None
    header = json.loads(path.read_text())
    name = header.get("slot") if isinstance(header, dict) else None
    match = _NAME.match(name) if isinstance(name, str) else None
    if match is None or match[2]:
        raise ValueError(f"Invalid checkpoint slot in {path}")
    return name


def latest(root: Path) -> Path | None:
    """The snapshot a run of `root` resumes: the rolling or archival one that
    was committed last, never a final one. Blocking."""
    name = _named(root)
    if name is None:
        return None
    if not (root / name / _COMMITTED).is_file():
        # A save that rewrites the named directory died before it committed.
        logger.warning("%s names %s, which is not committed", root / LATEST, name)
        return None
    return root / name


def resolve(path: Path) -> Path:
    """The training snapshot `path` names: a `.pt` file, a committed snapshot
    directory, or the newest committed snapshot of a checkpoint root (its
    final one, if any). Blocking."""
    if path.suffix == ".pt":
        if not path.is_file():
            raise FileNotFoundError(f"No checkpoint file {path}")
        return path
    if (path / _COMMITTED).is_file():
        return path
    found = snapshots(path)
    if not found:
        raise FileNotFoundError(
            f"Not an FC2 checkpoint: {path} (no .pt file, committed snapshot "
            "directory or checkpoint root with one)"
        )
    logger.info("Reading the newest snapshot of %s: %s", path, found[-1].directory)
    return found[-1].directory


def reserve(root: Path, tier: Tier, step: int) -> str:
    """Name and claim the directory the next save of `tier` writes. The leader
    only: a rolling save takes the slot `latest.json` does not name."""
    if tier == "rolling":
        name = "b" if _named(root) == "a" else "a"
    else:
        name = f"step_{step:07d}" + ("_final" if tier == "final" else "")
    directory = root / name
    marker = directory / ".fc2-slot"
    if not marker.is_file():
        # Do not claim an existing directory or overwrite a foreign checkpoint.
        directory.mkdir(parents=True)
        marker.touch()
    # Invalidate our own directory before any rank writes new shards. DCP
    # creates fresh metadata only after the collective upload succeeds.
    (directory / _COMMITTED).unlink(missing_ok=True)
    return name


def publish(directory: Path, tier: Tier, header: dict[str, Any], keep: int) -> None:
    """Make the committed `directory` the snapshot its root resumes, then drop
    archival directories beyond the `keep` newest. The coordinator only, after
    every shard and `.metadata` were written. A final snapshot is not resumed."""
    if tier == "final":
        return
    root = directory.parent
    _write(root / LATEST, {**header, "slot": directory.name})
    if tier != "archival" or keep <= 0:
        return
    archival = sorted(
        (int(match[1]), path)
        for path in root.iterdir()
        if (match := _NAME.match(path.name)) and match[1] and not match[2]
    )
    for _, path in archival[:-keep]:
        # `latest.json` names the snapshot a resume needs, whatever its step.
        if path != directory:
            # Uncommit first: an interrupted removal must not read as a snapshot.
            (path / _COMMITTED).unlink(missing_ok=True)
            shutil.rmtree(path)
            logger.info("Removed old checkpoint %s", path)


def agree[T](root: Path, decide: Callable[[], T]) -> T:
    """What the leader decides about `root`, on every entry rank.

    Device thread of every entry rank, inside one SPMD call. Ranks can see
    different states of a shared filesystem, so only the leader looks at it,
    and a failure there raises on every rank.
    """
    world = current().world
    message: list[tuple[Any, str | None]] = [(None, None)]
    if world.entries.rank == 0:
        try:
            message = [(decide(), None)]
        except (OSError, ValueError) as error:
            message = [(None, str(error))]
    if world.entries.size > 1:
        dist.broadcast_object_list(message, group=world.checkpoint_group, group_src=0)
    value, error = message[0]
    if error is not None:
        raise RuntimeError(f"Cannot access checkpoint directory {root}: {error}")
    return value


if __name__ == "__main__":
    import tempfile

    from rich import print

    def commit(root: Path, tier: Tier, step: int, keep: int = 0) -> Path:
        directory = root / reserve(root, tier, step)
        write_header(directory, {"step": step})
        (directory / _COMMITTED).touch()
        publish(directory, tier, {"step": step}, keep)
        return directory

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp, "root")
        assert snapshots(root) == [] and latest(root) is None
        for step in (10, 20, 30, 40, 50):
            commit(root, "archival", step, keep=3)
        first = commit(root, "rolling", 55)
        commit(root, "final", 55)
        # Rotation keeps the newest archival directories and no other tier.
        assert [(s.step, s.tier) for s in snapshots(root)] == [
            (30, "archival"),
            (40, "archival"),
            (50, "archival"),
            (55, "rolling"),
            (55, "final"),
        ]
        # A path names itself, a root its newest snapshot: the final one.
        assert resolve(first) == first
        assert resolve(root).name == "step_0000055_final"
        # The last commit is resumed, and the next rolling save spares it.
        assert latest(root) == first and reserve(root, "rolling", 60) == "b"
        assert latest(root) == first and header(first) == {"step": 55}
        # An older step committed later is what a resume needs. Rotation
        # keeps it although newer directories fill the quota.
        again = commit(root, "archival", 20, keep=3)
        assert latest(root) == again and len(snapshots(root)) == 6
        # A directory without `.metadata` is not a snapshot.
        (again / _COMMITTED).unlink()
        assert latest(root) is None and again not in [s[2] for s in snapshots(root)]
        # A final snapshot is never resumed and never rotated.
        root = Path(tmp, "final")
        commit(root, "final", 5)
        commit(root, "archival", 6, keep=1)
        commit(root, "archival", 7, keep=1)
        assert [(s.step, s.tier) for s in snapshots(root)] == [
            (5, "final"),
            (7, "archival"),
        ]
        # A foreign directory is not claimed.
        (root / "a").mkdir()
        try:
            reserve(root, "rolling", 8)
        except FileExistsError:
            pass
        else:
            raise AssertionError("claimed a directory another program made")
    print("[green]retention, selection and slot reservation ok[/green]")
