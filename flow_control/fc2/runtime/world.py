"""Process groups for one torchrun job. Each independent collective order owns a group."""

import asyncio
import os
from functools import cached_property
from itertools import count

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

_runs = count()


class World:
    """All entries run SPMD. Sharded actors share a one-dimensional mesh."""

    control_group: dist.ProcessGroup | None = None

    def __init__(self, kind: str):
        self.rank = int(os.environ.get("RANK", "0"))
        self.size = int(os.environ.get("WORLD_SIZE", "1"))
        if kind == "cuda":
            index = (
                int(os.environ["LOCAL_RANK"])
                if self.size > 1
                else torch.cuda.current_device()
            )
            torch.cuda.set_device(index)
            self.device = torch.device("cuda", index)
        else:
            self.device = torch.device("cpu")

    def open(self) -> None:
        if self.size == 1:
            return
        # torchrun keeps its store alive after destroy_process_group. Reusing
        # rendezvous keys can connect a new run to stale NCCL/Gloo endpoints.
        store, rank, size = next(dist.rendezvous("env://"))
        cuda = self.device.type == "cuda"
        dist.init_process_group(
            "nccl" if cuda else "gloo",
            store=dist.PrefixStore(f"fc2-{next(_runs)}", store),
            rank=rank,
            world_size=size,
            device_id=self.device if cuda else None,
        )
        self.control_group = self._gloo("fc2.control")

    def close(self) -> None:
        if self.size > 1 and dist.is_initialized():
            dist.destroy_process_group()

    @staticmethod
    def _gloo(name: str) -> dist.ProcessGroup:
        group = dist.new_group(backend="gloo", group_desc=name)
        assert isinstance(group, dist.ProcessGroup)
        return group

    @cached_property
    def checkpoint_group(self) -> dist.ProcessGroup | None:
        """The first use is collective, even if subsequent uploads run in a worker."""
        return self._gloo("fc2.checkpoint") if self.size > 1 else None

    @cached_property
    def mesh(self) -> DeviceMesh | None:
        if self.size == 1:
            return None
        assert dist.group.WORLD is not None
        return DeviceMesh.from_group(dist.group.WORLD, self.device.type)

    async def barrier(self) -> None:
        if self.size > 1:
            await asyncio.to_thread(lambda: dist.barrier(group=self.control_group))

    async def broadcast(self, flag: bool) -> bool:
        if self.size == 1:
            return flag
        value = torch.tensor(int(flag))
        await asyncio.to_thread(dist.broadcast, value, src=0, group=self.control_group)
        return bool(value)

    async def mean(self, value: float) -> float:
        if self.size == 1:
            return value
        total = torch.tensor(value, dtype=torch.float64)
        await asyncio.to_thread(
            lambda: dist.all_reduce(total, group=self.control_group)
        )
        return float(total) / self.size

    async def agree(self, phase: str) -> None:
        """Wait while still servicing incoming work and check the entry decision."""
        if self.size == 1:
            return
        phases = [None] * self.size
        await asyncio.to_thread(
            dist.all_gather_object, phases, phase, group=self.control_group
        )
        if any(p != phase for p in phases):
            raise RuntimeError(f"FC2 ranks reached different boundaries: {phases}")
