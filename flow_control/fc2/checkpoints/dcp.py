"""DCP snapshot directories of a checkpoint root, on any number of ranks."""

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
    """Write one reserved directory, then commit it from DCP's coordinator."""

    def __init__(
        self,
        directory: Path,
        tier: manifest.Tier,
        header: dict[str, Any],
        keep: int,
    ) -> None:
        self.directory = directory
        self.tier: manifest.Tier = tier
        self.header = header
        self.keep = keep
        super().__init__(directory, overwrite=False)

    def finish(self, metadata: dcp.Metadata, results: list[list[WriteResult]]) -> None:
        # DCP runs finish after all shards succeeded and propagates an error
        # from here to the entire checkpoint group. Its `.metadata` commits
        # the directory, so the header is there first.
        manifest.write_header(self.directory, self.header)
        super().finish(metadata, results)
        manifest.publish(self.directory, self.tier, self.header, self.keep)
        logger.info("Saved step %d to %s", self.header["step"], self.directory)


@op.spmd
def start_save(
    model: LearnableMixin,
    root: Path,
    tier: manifest.Tier,
    progress: dict[str, Any],
    keep: int,
) -> Future:
    """Stage a snapshot of `model` for `tier` of `root`, with `progress` as its
    header. The returned future completes when the upload has been committed
    and, for an archival snapshot, all but the `keep` newest were removed."""
    model.check_training_use()
    step = progress["step"]
    name = manifest.agree(root, lambda: manifest.reserve(root, tier, step))
    writer = _Writer(
        root / name, tier, {**progress, "variants": model.variant_config()}, keep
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
def load(
    model: LearnableMixin, source: Path, plan: dict[str, Any], *, latest: bool
) -> dict[str, Any] | None:
    """Restore the snapshot directory `source` into `model` and return its
    header. With `latest`, `source` is a root and its last committed rolling or
    archival snapshot is restored; None when it has none."""
    model.check_training_use()

    def choose() -> tuple[str, dict[str, Any]] | None:
        directory = manifest.latest(source) if latest else source
        if directory is None:
            return None
        return str(directory), manifest.header(directory)

    chosen = manifest.agree(source, choose)
    if chosen is None:
        return None
    directory, header = chosen
    manifest.check_plan(
        Path(directory), header, {**plan, "variants": model.variant_config()}
    )
    logger.info("Restoring step %d from %s", header["step"], directory)
    group = current().world.checkpoint_group
    state = model.state_dict()
    try:
        dcp.load(
            state,
            checkpoint_id=directory,
            process_group=group,
            no_dist=group is None,
        )
    except dcp.CheckpointException as error:
        raise RuntimeError(f"Cannot restore {directory}") from error
    model.load_state_dict(state)
    return header
