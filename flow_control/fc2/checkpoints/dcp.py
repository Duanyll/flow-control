"""A DCP directory with two alternating slots, on any number of ranks."""

from concurrent.futures import Future
from pathlib import Path
from typing import Any

import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.storage import WriteResult

from flow_control.fc2.models import LearnableMixin
from flow_control.fc2.runtime import current, op
from flow_control.utils.logging import get_logger

from . import manifest

logger = get_logger(__name__)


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
        manifest.publish(self.root, self.header)
        logger.info("Saved step %d to %s", self.header["step"], self.root)


@op.spmd
def start_save(model: LearnableMixin, root: Path, progress: dict[str, Any]) -> Future:
    """Stage a snapshot of `model` with `progress` as its header. The returned
    future completes when the upload has been published."""
    model.check_training_use()
    slot = manifest.read(root, reserve=True)["slot"]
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
def load(model: LearnableMixin, root: Path, plan: dict[str, Any]) -> dict[str, Any]:
    """Restore the committed snapshot into `model` and return its header."""
    model.check_training_use()
    header = manifest.read(root)
    if not header:
        raise FileNotFoundError(f"No completed checkpoint in {root}")
    manifest.check_plan(root, header, {**plan, "variants": model.variant_config()})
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
