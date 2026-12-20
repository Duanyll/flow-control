"""`latest.json`: which slot of a checkpoint directory holds the committed snapshot."""

import json
from pathlib import Path
from typing import Any

import torch.distributed as dist

from flow_control.fc2.runtime import current

LATEST = "latest.json"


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


def _reserve(root: Path, active: str | None) -> str:
    slot = "b" if active == "a" else "a"
    directory = root / slot
    marker = directory / ".fc2-slot"
    if not marker.is_file():
        # Do not claim an existing directory or overwrite a foreign checkpoint.
        directory.mkdir(parents=True)
        marker.touch()
    # Invalidate our inactive slot before any rank writes new shards. DCP
    # creates fresh metadata only after the collective upload succeeds.
    (directory / ".metadata").unlink(missing_ok=True)
    return slot


def read(root: Path, *, reserve: bool = False) -> dict[str, Any]:
    """The committed header, or with `reserve` the slot the next save writes.

    Device thread of every entry rank, inside one SPMD call. All ranks must use
    the same slot even when filesystem metadata is cached.
    """
    world = current().world
    header: dict[str, Any] = {}
    if world.entries.rank == 0:
        try:
            path = root / LATEST
            if path.exists():
                header = json.loads(path.read_text())
                if not isinstance(header, dict) or header.get("slot") not in ("a", "b"):
                    raise ValueError(f"Invalid checkpoint slot in {path}")
            if reserve:
                header = {"slot": _reserve(root, header.get("slot"))}
        except (OSError, ValueError) as error:
            header = {"error": str(error)}
    if world.entries.size > 1:
        message = [header]
        dist.broadcast_object_list(message, group=world.checkpoint_group, group_src=0)
        header = message[0]
    if "error" in header:
        raise RuntimeError(
            f"Cannot access checkpoint directory {root}: {header['error']}"
        )
    return header


def publish(root: Path, header: dict[str, Any]) -> None:
    """Commit `header` as the latest snapshot. The coordinator only, after every
    shard of its slot was written."""
    tmp = root / (LATEST + ".tmp")
    tmp.write_text(json.dumps(header))
    tmp.replace(root / LATEST)
