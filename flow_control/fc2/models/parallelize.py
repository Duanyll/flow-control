"""Build one full seed, then materialize only this rank's FSDP2 shards."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, fully_shard


def ensure_seed(
    path: Path,
    signature: str,
    build: Callable[[], nn.Module],
    group: dist.ProcessGroup,
) -> None:
    """Only rank zero needs enough CPU RAM for a dense model."""
    error: list[str | None] = [None]
    if group.rank() == 0 and not path.exists():
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as directory:
                staging = Path(directory, "seed")
                dcp.save(
                    {"model": build().state_dict(), "signature": signature},
                    checkpoint_id=staging,
                    no_dist=True,
                )
                staging.rename(path)
        except (Exception, dcp.CheckpointException) as exc:
            error[0] = str(exc)
    dist.broadcast_object_list(error, group=group, group_src=0)
    if error[0] is not None:
        raise RuntimeError(f"Cannot create seed {path}: {error[0]}")


def materialize(
    model: nn.Module,
    units: Sequence[nn.Module],
    mesh: DeviceMesh,
    device: torch.device,
    group: dist.ProcessGroup,
    path: Path,
    signature: str,
) -> None:
    """Shard `units` inside out and then the root around them, and restore the
    strict DTensor template from the seed.

    `signature` is the JSON object the seed was declared with. A seed built
    from another one is rejected before its weights are read: DCP itself only
    reports the keys a stale seed lacks.
    """
    stamp = {"signature": ""}
    dcp.load(stamp, checkpoint_id=path, process_group=group)
    if stamp["signature"] != signature:
        built, declared = json.loads(stamp["signature"] or "{}"), json.loads(signature)
        changed = sorted(
            key
            for key in built.keys() | declared.keys()
            if built.get(key) != declared.get(key)
        )
        raise ValueError(
            f"Seed {path} does not match this actor's declaration: {changed} changed "
            "since it was built. Point seed_checkpoint at a fresh path."
        )
    for unit in units:
        fully_shard(unit, mesh=mesh)
    fully_shard(model, mesh=mesh)
    model.to_empty(device=device)
    state = {"model": model.state_dict()}
    dcp.load(state, checkpoint_id=path, process_group=group)
    model.load_state_dict(state["model"], strict=True)


def shard(
    model: nn.Module,
    blocks: Sequence[nn.Module],
    mesh: DeviceMesh,
    device: torch.device,
    group: dist.ProcessGroup,
    path: Path,
    signature: str,
) -> None:
    """Materialize a DiT: its repeated blocks, then its full variant copies."""
    copies = list(model.get_submodule("variants").children())
    materialize(model, [*blocks, *copies], mesh, device, group, path, signature)
    if copies:
        # An independent copy can be the first branch called. FSDP2 otherwise
        # lazily marks that child as root, then fails on the first base call.
        # unshard() initializes a parameter group but does not discover roots.
        assert isinstance(model, FSDPModule)
        model._get_fsdp_state()._lazy_init()
