"""Deployment, entry control and fixed per-actor meshes for a torchrun job."""

import asyncio
import hashlib
import os
import traceback
from dataclasses import dataclass
from functools import cached_property
from itertools import batched, count

import torch
import torch.distributed as dist
from pydantic import PositiveInt
from torch.distributed.device_mesh import DeviceMesh

from .actors import Config

_runs = count()
type Ranks = tuple[int, ...]
type Decision = tuple[str, str | None]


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
        ranks=list(ranks), backend=backend, group_desc=name, device_id=device
    )
    return group if isinstance(group, dist.ProcessGroup) else None


class Group:
    """Control collectives use group-local indices and never occupy the device thread."""

    def __init__(self, ranks: Ranks, rank: int):
        self.ranks = ranks
        self.size = len(ranks)
        self.rank = ranks.index(rank) if rank in ranks else -1
        self.control_group: dist.ProcessGroup | None = None

    async def barrier(self) -> None:
        if self.size > 1:
            await asyncio.to_thread(lambda: dist.barrier(group=self.control_group))

    async def broadcast(self, flag: bool) -> bool:
        if self.size == 1:
            return flag
        value = torch.tensor(int(flag))
        await asyncio.to_thread(
            dist.broadcast, value, src=self.ranks[0], group=self.control_group
        )
        return bool(value)

    async def mean(self, value: float) -> float:
        if self.size == 1:
            return value
        total = torch.tensor(value, dtype=torch.float64)
        await asyncio.to_thread(
            lambda: dist.all_reduce(total, group=self.control_group)
        )
        return float(total) / self.size


@dataclass
class Topology:
    ranks: Ranks
    replicas: tuple[Ranks, ...]
    mesh: DeviceMesh | None = None
    control: dist.ProcessGroup | None = None
    shard_control: dist.ProcessGroup | None = None

    def rendezvous(self, actor: str, method: str) -> None:
        """One fixed-size Gloo exchange before issuing a mesh-wide operation."""
        assert self.control is not None
        key = hashlib.blake2b(f"{actor}:{method}".encode(), digest_size=8).digest()
        token = torch.tensor(
            [int.from_bytes(key, signed=True)], dtype=torch.int64, device="cpu"
        )
        tokens = token.new_empty(len(self.ranks))
        dist.all_gather_into_tensor(tokens, token, group=self.control)
        if not torch.all(tokens == token):
            raise RuntimeError(
                f"Mesh {self.ranks} disagrees on SPMD operation {actor}.{method}"
            )

    def open(self, world: "World") -> None:
        if len(self.ranks) == 1:
            return
        # Passive workers can be in world.agree while an RPC invokes the mesh.
        self.control = _new_group(self.ranks, "fc2.mesh")
        backend = "nccl" if world.is_cuda(self.ranks[0]) else "gloo"

        # All ranks create groups in exactly the same order, including nonmembers.
        def axis(
            groups: tuple[Ranks, ...], name: str, *, control: bool = False
        ) -> dist.ProcessGroup | None:
            selected = None
            for ranks in groups:
                if ranks == world.ranks and not control:
                    selected = dist.group.WORLD
                else:
                    group = _new_group(ranks, name, "gloo" if control else backend)
                    if group is not None:
                        selected = group
            return selected

        shard = axis(self.replicas, "fc2.shard")
        # The shard can still be serving forwards while a member is already
        # waiting in the mesh rendezvous. These two Gloo sequences are independent.
        if len(self.replicas[0]) > 1:
            self.shard_control = axis(self.replicas, "fc2.shard_control", control=True)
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


class World(Group):
    def __init__(
        self,
        kind: str,
        cpu_ranks: Ranks,
        entry_ranks: Ranks | None,
        meshes: dict[str, Mesh],
    ):
        super().__init__(
            tuple(range(int(os.environ.get("WORLD_SIZE", "1")))),
            int(os.environ.get("RANK", "0")),
        )
        self.cpu_ranks = cpu_ranks
        self.cuda = kind == "cuda"
        if not set(cpu_ranks).issubset(self.ranks):
            raise ValueError(f"Invalid CPU ranks {cpu_ranks}")
        entries = self.ranks if entry_ranks is None else self.validate(entry_ranks)
        self.entries = self if entries == self.ranks else Group(entries, self.rank)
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

    def open(self) -> None:
        if self.size == 1:
            return
        store, rank, size = next(dist.rendezvous("env://"))
        cuda = self.cuda and not self.cpu_ranks
        dist.init_process_group(
            "nccl" if cuda else "gloo",
            store=dist.PrefixStore(f"fc2-{next(_runs)}", store),
            rank=rank,
            world_size=size,
            device_id=self.device if cuda else None,
        )
        if self.cpu_ranks:
            # A CPU caller may have no CUDA visibility, even when workers use NCCL.
            kinds = [""] * self.size
            dist.all_gather_object(kinds, self.device.type)
            self.cuda = "cuda" in kinds
            if any(self.is_cuda(i) != (kind == "cuda") for i, kind in enumerate(kinds)):
                raise ValueError(
                    f"Set cpu_ranks for every CPU-only process, got {kinds}"
                )
            for topology in self._meshes:
                if len({kinds[i] for i in topology.ranks}) != 1:
                    raise ValueError(f"Mesh {topology.ranks} mixes CPU and CUDA ranks")
        self.control_group = _new_group(self.ranks, "fc2.control")
        if self.entries is not self:
            if self.entries.size > 1:
                self.entries.control_group = _new_group(
                    self.entries.ranks, "fc2.entries"
                )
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
                error.add_note(f"FC2 device failure on rank {self.rank} of {self.size}")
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

    async def agree(self, decision: Decision | None) -> Decision:
        """Workers wait without voting and can keep executing incoming calls."""
        if self.size == 1:
            assert decision is not None
            return decision
        decisions: list[Decision | None] = [None] * self.size
        await asyncio.to_thread(
            dist.all_gather_object, decisions, decision, group=self.control_group
        )
        first = decisions[self.entries.ranks[0]]
        if first is None or any(decisions[i] != first for i in self.entries.ranks):
            raise RuntimeError(f"FC2 entries reached different boundaries: {decisions}")
        return first
