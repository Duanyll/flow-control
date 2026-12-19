"""Deployment, entry ranks and fixed per-actor meshes for a torchrun job."""

import json
import os
import sys
import traceback
from dataclasses import dataclass
from datetime import timedelta
from functools import cached_property
from itertools import batched, count
from typing import Any

import torch
import torch.distributed as dist
from pydantic import PositiveInt
from torch.distributed.device_mesh import DeviceMesh

from .actors import Config, current

_runs = count()
type Ranks = tuple[int, ...]

# Gloo aborts a collective whose peer is late. Writing a seed or a checkpoint
# can keep the other ranks waiting for longer than its 30 minute default.
_PATIENCE = timedelta(days=1)


class Mesh(Config):
    """Consecutive groups of shard ranks form independent model replicas."""

    ranks: Ranks | None = None
    shard: PositiveInt


def _new_group(
    ranks: Ranks, name: str, backend: str = "gloo"
) -> dist.ProcessGroup | None:
    # CPU entry ranks shift device indices relative to global rank. NCCL
    # must bind to the assigned GPU before its first collective.
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if backend == "nccl" and dist.get_rank() in ranks
        else None
    )
    group = dist.new_group(
        ranks=list(ranks),
        backend=backend,
        group_desc=name,
        device_id=device,
        timeout=_PATIENCE if backend == "gloo" else None,
    )
    return group if isinstance(group, dist.ProcessGroup) else None


class Group:
    """The entry ranks. They exchange small host values in program order."""

    def __init__(self, ranks: Ranks, rank: int):
        self.ranks = ranks
        self.size = len(ranks)
        self.rank = ranks.index(rank) if rank in ranks else -1

    async def gather(self, tag: str, value: Any = None) -> list[Any]:
        """One value per entry, in rank order. Every entry makes the same call."""
        return await current().control.gather("entries", self.ranks, tag, value)

    async def barrier(self) -> None:
        await self.gather("barrier")

    async def broadcast(self, flag: bool) -> bool:
        return (await self.gather("broadcast", flag))[0]

    async def mean(self, value: float) -> float:
        return sum(await self.gather("mean", value)) / self.size


@dataclass
class Topology:
    ranks: Ranks
    replicas: tuple[Ranks, ...]
    mesh: DeviceMesh | None = None
    io: dist.ProcessGroup | None = None  # seed files

    def replica(self, rank: int) -> Ranks:
        return next(group for group in self.replicas if rank in group)

    def open(self, world: "World") -> None:
        if len(self.ranks) == 1:
            return
        self.io = _new_group(self.ranks, "fc2.mesh")
        backend = "nccl" if world.is_cuda(self.ranks[0]) else "gloo"

        # All ranks create groups in exactly the same order, including nonmembers.
        def axis(groups: tuple[Ranks, ...], name: str) -> dist.ProcessGroup | None:
            selected = None
            for ranks in groups:
                if ranks == world.ranks:
                    selected = dist.group.WORLD
                else:
                    group = _new_group(ranks, name, backend)
                    if group is not None:
                        selected = group
            return selected

        shard = axis(self.replicas, "fc2.shard")
        if len(self.replicas) == 1:
            if shard is not None:
                self.mesh = DeviceMesh.from_group(
                    shard, world.device.type, mesh_dim_names=("shard",)
                )
        else:
            replicate = axis(tuple(zip(*self.replicas, strict=True)), "fc2.replicate")
            if shard is not None and replicate is not None:
                self.mesh = DeviceMesh.from_group(
                    [replicate, shard],
                    world.device.type,
                    mesh=self.replicas,
                    mesh_dim_names=("replicate", "shard"),
                )


class World:
    def __init__(
        self,
        kind: str,
        cpu_ranks: Ranks,
        entry_ranks: Ranks | None,
        meshes: dict[str, Mesh],
    ):
        self.ranks = tuple(range(int(os.environ.get("WORLD_SIZE", "1"))))
        self.size = len(self.ranks)
        self.rank = int(os.environ.get("RANK", "0"))
        self.cpu_ranks = cpu_ranks
        self.cuda = kind == "cuda"
        if not set(cpu_ranks).issubset(self.ranks):
            raise ValueError(f"Invalid CPU ranks {cpu_ranks}")
        entries = self.ranks if entry_ranks is None else self.validate(entry_ranks)
        self.entries = Group(entries, self.rank)
        self.topology: dict[str, Topology] = {}
        unique: dict[tuple[Ranks, int], Topology] = {}
        for name, spec in sorted(meshes.items()):
            ranks = self.ranks if spec.ranks is None else self.validate(spec.ranks)
            if len(ranks) % spec.shard:
                raise ValueError(f"Mesh {name!r} requires whole shards of {spec.shard}")
            self.topology[name] = unique.setdefault(
                (ranks, spec.shard), Topology(ranks, tuple(batched(ranks, spec.shard)))
            )
        self._meshes = tuple(unique.values())
        if self.is_cuda(self.rank):
            start = self.rank - int(os.environ.get("LOCAL_RANK", "0"))
            index = (
                sum(self.is_cuda(i) for i in range(start, self.rank))
                if self.size > 1
                else torch.cuda.current_device()
            )
            torch.cuda.set_device(index)
            self.device = torch.device("cuda", index)
        else:
            self.device = torch.device("cpu")

    def validate(self, ranks: Ranks) -> Ranks:
        if (
            not ranks
            or tuple(sorted(set(ranks))) != ranks
            or ranks[0] < 0
            or ranks[-1] >= self.size
        ):
            raise ValueError(
                f"Expected increasing ranks in [0, {self.size}), got {ranks}"
            )
        return ranks

    def is_cuda(self, rank: int) -> bool:
        return self.cuda and rank not in self.cpu_ranks

    def exchange(self, key: str, value: Any) -> list[Any]:
        """Publish one JSON value per rank through the launcher's store. Blocks."""
        self._store.set(f"{key}/{self.rank}", json.dumps(value))
        return [json.loads(self._store.get(f"{key}/{i}")) for i in self.ranks]

    def open(self) -> None:
        if self.size == 1:
            return
        store, rank, size = next(dist.rendezvous("env://"))
        self._store = dist.PrefixStore(f"fc2-{next(_runs)}", store)
        # A CPU caller may have no CUDA visibility, even when workers use NCCL.
        kinds = self.exchange("device", self.device.type)
        self.cuda = "cuda" in kinds
        if any(self.is_cuda(i) != (kind == "cuda") for i, kind in enumerate(kinds)):
            raise ValueError(f"Set cpu_ranks for every CPU-only process, got {kinds}")
        for topology in self._meshes:
            if len({kinds[i] for i in topology.ranks}) != 1:
                raise ValueError(f"Mesh {topology.ranks} mixes CPU and CUDA ranks")
        nccl = self.cuda and not self.cpu_ranks
        dist.init_process_group(
            "nccl" if nccl else "gloo",
            store=self._store,
            rank=rank,
            world_size=size,
            device_id=self.device if nccl else None,
        )
        if self.entries.size < self.size:
            # Non-entry workers must join group creation before serving. Even a
            # single writer needs a CPU group when the default backend is NCCL.
            _ = self.checkpoint_group
        for topology in self._meshes:
            topology.open(self)

    def close(self) -> None:
        if self.size > 1 and dist.is_initialized():
            dist.destroy_process_group()

    def abort_distributed(self, error: BaseException) -> None:
        """Leave peer termination to the launcher. Even cleanup can need a missing rank."""
        if self.size > 1:
            try:
                error.add_note(f"FC2 failure on rank {self.rank} of {self.size}")
                sys.stdout.flush()
                os.write(
                    2,
                    "".join(traceback.format_exception(error)).encode(errors="replace"),
                )
            finally:
                os._exit(1)

    @cached_property
    def checkpoint_group(self) -> dist.ProcessGroup | None:
        return (
            _new_group(self.entries.ranks, "fc2.checkpoint") if self.size > 1 else None
        )
