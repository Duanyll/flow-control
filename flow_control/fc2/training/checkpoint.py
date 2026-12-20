"""Checkpoint a completed optimizer update. Only the actor sees live model state.

A snapshot pairs the model's training state with the entry's progress: the plan
it must match on resume, the committed step and `state`, named JSON values the
entry carries between updates on behalf of its algorithm.
"""

import asyncio
import json
import tempfile
import time
from collections.abc import AsyncGenerator, Mapping
from concurrent.futures import Future
from contextlib import asynccontextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from pydantic import PositiveFloat
from torch.distributed.checkpoint.storage import WriteResult

from flow_control.fc2.models import LearnableMixin
from flow_control.fc2.runtime import Config, current, op
from flow_control.utils.logging import get_logger

logger = get_logger(__name__)


class Checkpoint(Config):
    """A .pt file on one rank, or a DCP directory on any number of ranks."""

    path: Path
    seconds: PositiveFloat = 1800
    resume: bool = False

    def check_path(self) -> None:
        if self.path.suffix == ".pt" and current().world.entries.size > 1:
            raise ValueError(
                "Sharded training requires a checkpoint directory instead of a .pt file"
            )

    def write(self, state: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.path.parent) as directory:
            tmp = Path(directory, "checkpoint.pt")
            torch.save(state, tmp)
            tmp.replace(self.path)

    async def save(
        self,
        model: LearnableMixin,
        plan: dict[str, int],
        step: int,
        state: Mapping[str, Any],
    ) -> asyncio.Future[Any] | None:
        progress = {**plan, "step": step, "state": dict(state)}
        if self.path.suffix == ".pt":
            await asyncio.to_thread(
                self.write, {**progress, "model": await model.training_state()}
            )
            logger.info("Saved step %d to %s", step, self.path)
            return None
        return asyncio.wrap_future(await _start_dcp(model, self.path, progress))

    async def restore(
        self, model: LearnableMixin, plan: dict[str, int]
    ) -> tuple[int, dict[str, Any]]:
        """The committed step and the named state saved with it."""
        if self.path.suffix != ".pt":
            progress = await _load_dcp(model, self.path, plan)
        else:
            progress = await asyncio.to_thread(
                torch.load, self.path, map_location="cpu", weights_only=True
            )
            _check_plan(self.path, progress, plan)
            await model.restore(progress["model"])
        return progress["step"], progress.get("state", {})


_NO_STATE: Mapping[str, Any] = MappingProxyType({})


class Save(Protocol):
    async def __call__(self, step: int, state: Mapping[str, Any] = ...) -> None:
        """Save `step` if it is due. `state` is the entry's named state as of
        that step: JSON values, equal on every entry."""


@asynccontextmanager
async def saves(
    checkpoint: Checkpoint | None,
    model: LearnableMixin,
    plan: dict[str, int],
    target: int,
) -> AsyncGenerator[Save]:
    """Save completed updates on the leader's clock. Keep one upload in flight."""
    last = time.monotonic()
    pending = None

    async def save(step: int, state: Mapping[str, Any] = _NO_STATE) -> None:
        nonlocal pending, last
        if checkpoint is None:
            return
        if step != target and not await current().world.entries.broadcast(
            time.monotonic() - last >= checkpoint.seconds
        ):
            return
        if pending is not None:
            await asyncio.shield(pending)
        pending = await checkpoint.save(model, plan, step, state)
        last = time.monotonic()

    try:
        yield save
    finally:
        if pending is not None:
            await pending


def _check_plan(path: Path, state: dict[str, Any], expected: dict[str, Any]) -> None:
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


def _manifest(root: Path, *, reserve: bool = False) -> dict[str, Any]:
    """All ranks must use the same slot even when filesystem metadata is cached."""
    world = current().world
    header: dict[str, Any] = {}
    if world.entries.rank == 0:
        try:
            path = root / "latest.json"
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


class _Writer(dcp.FileSystemWriter):
    """Write into the inactive slot, then publish from DCP's coordinator."""

    def __init__(self, root: Path, header: dict[str, Any]) -> None:
        self.root = root
        self.header = header
        super().__init__(root / header["slot"], overwrite=False)

    def finish(self, metadata: dcp.Metadata, results: list[list[WriteResult]]) -> None:
        # DCP runs finish after all shards succeeded and propagates publication
        # errors to the entire checkpoint group.
        super().finish(metadata, results)
        tmp = self.root / "latest.json.tmp"
        tmp.write_text(json.dumps(self.header))
        tmp.replace(self.root / "latest.json")
        logger.info("Saved step %d to %s", self.header["step"], self.root)


@op.spmd
def _start_dcp(model: LearnableMixin, root: Path, progress: dict[str, Any]) -> Future:
    model.check_training_use()
    slot = _manifest(root, reserve=True)["slot"]
    writer = _Writer(
        root, {**progress, "slot": slot, "variants": model.variant_config()}
    )
    # FileSystemWriter stages a synchronous CPU snapshot on this device
    # thread. Only the independent upload and its Gloo collectives overlap training.
    group = current().world.checkpoint_group
    result = dcp.async_save(
        model.state_dict(),
        storage_writer=writer,
        process_group=group,
        no_dist=group is None,
    )
    assert isinstance(result, Future)
    return result


@op.spmd
def _load_dcp(
    model: LearnableMixin, root: Path, plan: dict[str, int]
) -> dict[str, Any]:
    model.check_training_use()
    header = _manifest(root)
    if not header:
        raise FileNotFoundError(f"No completed checkpoint in {root}")
    _check_plan(root, header, {**plan, "variants": model.variant_config()})
    group = current().world.checkpoint_group
    state = model.state_dict()
    try:
        dcp.load(
            state,
            checkpoint_id=root / header["slot"],
            process_group=group,
            no_dist=group is None,
        )
    except dcp.CheckpointException as error:
        raise RuntimeError(f"Cannot restore {root}") from error
    model.load_state_dict(state)
    return header
