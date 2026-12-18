"""Build one full seed, then materialize only this rank's FSDP2 shards."""

from collections.abc import Callable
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


def shard(
    model: nn.Module,
    mesh: DeviceMesh,
    device: torch.device,
    group: dist.ProcessGroup,
    path: Path,
    signature: str,
) -> None:
    """Shard repeated blocks inside out, then restore the strict DTensor template."""
    blocks = getattr(model, "_no_split_modules", ())
    for module in list(model.modules()):
        if type(module).__name__ in blocks:
            fully_shard(module, mesh=mesh)
    for copy in model.get_submodule("variants").children():
        fully_shard(copy, mesh=mesh)
    fully_shard(model, mesh=mesh)
    model.to_empty(device=device)
    state = {"model": model.state_dict(), "signature": ""}
    dcp.load(state, checkpoint_id=path, process_group=group)
    if state["signature"] != signature:
        raise ValueError(f"Seed {path} does not match this model and its variants")
    model.load_state_dict(state["model"], strict=True)
    if any(model.get_submodule("variants").children()):
        # An independent copy can be the first branch called. FSDP2 otherwise
        # lazily marks that child as root, then fails on the first base call.
        # unshard() initializes a parameter group but does not discover roots.
        assert isinstance(model, FSDPModule)
        model._get_fsdp_state()._lazy_init()
