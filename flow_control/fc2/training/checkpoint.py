"""Checkpoint a completed optimizer update. Only the actor sees live model state."""

import asyncio
import json
import tempfile
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from pydantic import PositiveFloat
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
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
        if self.path.suffix == ".pt" and current().world.size > 1:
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
        self, model: LearnableMixin, plan: dict[str, int], step: int
    ) -> asyncio.Future[Any] | None:
        state = {**plan, "step": step}
        if self.path.suffix == ".pt":
            await asyncio.to_thread(
                self.write, {**state, "model": await model.training_state()}
            )
            logger.info("Saved step %d to %s", step, self.path)
            return None
        return asyncio.wrap_future(await _start_dcp(model, self.path, state))

    async def restore(self, model: LearnableMixin, plan: dict[str, int]) -> int:
        if self.path.suffix != ".pt":
            return await _load_dcp(model, self.path, plan)
        state = await asyncio.to_thread(
            torch.load, self.path, map_location="cpu", weights_only=True
        )
        _check_plan(self.path, state, plan)
        await model.restore(state["model"])
        return state["step"]


def _check_plan(path: Path, state: dict[str, Any], expected: dict[str, Any]) -> None:
    for key, value in expected.items():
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
    if world.rank == 0:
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
    if world.size > 1:
        message = [header]
        dist.broadcast_object_list(message, group=world.checkpoint_group)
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


_OPTIONS = StateDictOptions(ignore_frozen_params=True, strict=False)


def _state(model: LearnableMixin) -> dict[str, Any]:
    # Keep the DTensor layouts and optimizer FQNs. Frozen EMA slots are part
    # of the resume state even though they have no optimizer moments.
    assert model._optimizer is not None and model._scheduler is not None
    return {
        "parameters": model.checkpoint_weights(),
        "optimizer": get_optimizer_state_dict(
            model.model, model._optimizer, options=_OPTIONS
        ),
        "scheduler": model._scheduler.state_dict(),
    }


@op
def _start_dcp(model: LearnableMixin, root: Path, progress: dict[str, int]) -> Future:
    slot = _manifest(root, reserve=True)["slot"]
    writer = _Writer(
        root, {**progress, "slot": slot, "variants": model.variant_config()}
    )
    # FileSystemWriter stages a synchronous CPU snapshot on this device
    # thread. Only the independent upload and its Gloo collectives overlap training.
    group = current().world.checkpoint_group
    result = dcp.async_save(
        _state(model), storage_writer=writer, process_group=group, no_dist=group is None
    )
    assert isinstance(result, Future)
    return result


@op
def _load_dcp(model: LearnableMixin, root: Path, plan: dict[str, int]) -> int:
    header = _manifest(root)
    if not header:
        raise FileNotFoundError(f"No completed checkpoint in {root}")
    _check_plan(root, header, {**plan, "variants": model.variant_config()})
    group = current().world.checkpoint_group
    state = _state(model)
    try:
        dcp.load(
            state,
            checkpoint_id=root / header["slot"],
            process_group=group,
            no_dist=group is None,
        )
    except dcp.CheckpointException as error:
        raise RuntimeError(f"Cannot restore {root}") from error
    assert model._optimizer is not None and model._scheduler is not None
    set_model_state_dict(
        model.model, state["parameters"], options=StateDictOptions(strict=False)
    )
    set_optimizer_state_dict(
        model.model, model._optimizer, state["optimizer"], options=_OPTIONS
    )
    model._scheduler.load_state_dict(state["scheduler"])
    return header["step"]
