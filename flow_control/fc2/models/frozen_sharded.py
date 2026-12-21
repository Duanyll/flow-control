"""A frozen network that one GPU cannot hold, as FSDP2 shards on the ranks of a mesh."""

import json
from abc import abstractmethod
from collections.abc import Hashable
from pathlib import Path
from typing import Any, ClassVar

import torch
from torch import nn

from flow_control.fc2.runtime import Row, op
from flow_control.utils.logging import get_logger

from .blocks.checkpoint import find_blocks
from .frozen import FrozenModel
from .parallelize import ensure_seed, materialize

logger = get_logger(__name__)


class ShardedFrozenModel(FrozenModel):
    """Listed in the job's `sharded` or `meshes`, the network is fully sharded
    over its repeated layers: a rank keeps its share of every weight, and a
    forward gathers one layer at a time. A request may reach any member of a
    shard group. Each launch is one network forward on every member, with a
    padding input where no request arrived, so the members enter the same
    FSDP2 units in the same order.

    Where the shard group is a single rank, and without a mesh, each rank
    holds a full copy, as a `FrozenModel` does.
    """

    seed_checkpoint: Path | None = None
    """A directory every rank of the mesh can read. The first rank builds the
    dense network on CPU once and writes it there; each rank then reads only
    its shards. Required when the network is sharded."""

    block_classes: ClassVar[tuple[str, ...]] = ()
    """Class names of the repeated layers, each one FSDP2 unit. Empty takes the
    network's `_no_split_modules`. Everything else forms the root unit, which
    every forward gathers."""
    runtime_fields: ClassVar[frozenset[str]] = frozenset(
        {"seed_checkpoint", "micro_batch_size"}
    )
    """Fields that leave the built weights alone. Every other field is part of
    the seed's signature. A family adds its own with
    `ShardedFrozenModel.runtime_fields | {...}`."""

    @abstractmethod
    def build(self, meta: bool) -> nn.Module:
        """The network of `self.loader`: with its weights, or with `meta` the
        same module on the meta device. The forward enters it through its own
        `forward`, where FSDP2 gathers the root unit.

        A sharded load fills the module from the seed alone, so both builds
        register every buffer persistent, at the dtype of the real load.
        """

    @abstractmethod
    def forward_batch(self, mode: Any, inputs: list[Row]) -> list[Any]:
        """Device thread, no grad. One network forward for the inputs of one
        mode, and one output per input."""

    @abstractmethod
    def _padding(self, mode: Any) -> Row:
        """The smallest input of `mode` whose forward enters every FSDP2 unit
        that a real input of that mode enters."""

    def blocks(self, model: nn.Module) -> list[nn.Module]:
        names = self.block_classes or getattr(model, "_no_split_modules", None)
        if not names:
            raise ValueError(
                f"{type(model).__name__} declares no repeated layers. Set "
                f"block_classes on {type(self).__name__}."
            )
        return find_blocks(model, sorted(names))

    def seed_config(self) -> dict[str, Any]:
        """What the seed was built from: the declaration without `runtime_fields`."""
        return self.model_dump(mode="json", exclude=set(self.runtime_fields))

    def load(self) -> None:
        mesh, group = self.mesh, self.mesh_group
        if self.shard_group is None or mesh is None or group is None:
            self.install(self.build(meta=False))
            return
        path = self.seed_checkpoint
        if path is None:
            raise ValueError(f"Sharded actor {self.name!r} requires seed_checkpoint")
        self.install(self.build(meta=True))
        model = self.model
        if lost := sorted(dict(model.named_buffers()).keys() - model.state_dict()):
            raise RuntimeError(
                f"{type(model).__name__} keeps the buffers {lost} out of its state "
                "dict, so a sharded load would leave them uninitialized. Register "
                f"them persistent in {type(self).__name__}.build, for both builds."
            )
        blocks = self.blocks(model)
        signature = json.dumps(self.seed_config(), sort_keys=True)
        ensure_seed(path, signature, lambda: self.build(meta=False), group)
        materialize(model, blocks, mesh, self.device, group, path, signature)
        logger.info(
            f"Loaded {self.name!r} as {len(blocks)} sharded layers and a root unit "
            f"over {mesh.size(-1)} ranks."
        )

    @op.batch(limit="micro_batch_size", sharded=True)
    @torch.no_grad()
    def _forward(self, mode: Hashable, inputs: list[Row]) -> list[Any]:
        # No inference_mode here. SFT backward can save these outputs for gradients.
        if inputs:
            return self.forward_batch(mode, inputs)
        # A shard member nobody called still gathers every unit with its peers.
        self.forward_batch(mode, [self._padding(mode)])
        return []


if __name__ == "__main__":
    # A toy network on two CPU ranks against the same actor without a mesh.
    import asyncio
    import os
    import socket
    import subprocess
    import sys
    from tempfile import TemporaryDirectory
    from typing import Literal

    from rich import print
    from torch import Tensor

    # Run as a script, this file is a second copy of the module the package
    # imported. Build on the package's classes.
    from flow_control.fc2.models import frozen_sharded as package
    from flow_control.fc2.models.loader import ModelLoader
    from flow_control.fc2.runtime import (
        ActorName,
        Binding,
        Entry,
        Runtime,
        current,
        host,
    )

    MODULE = "flow_control.fc2.models.frozen_sharded"

    class _Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 8)

        def forward(self, x: Tensor) -> Tensor:
            return x + torch.tanh(self.proj(x))

    class _Network(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(4, 8)
            self.layers = nn.ModuleList(_Layer() for _ in range(3))
            self.register_buffer("scale", torch.full((8,), 0.5))

        def forward(self, x: Tensor) -> Tensor:
            x = self.embed(x) * self.scale
            for layer in self.layers:
                x = layer(x)
            return x

    forwards: list[tuple[int, int]] = []  # batch and length of each network forward

    class _Toy(package.ShardedFrozenModel):
        type: Literal["toy"] = "toy"
        block_classes: ClassVar[tuple[str, ...]] = ("_Layer",)

        def build(self, meta: bool) -> nn.Module:
            device = torch.device("meta" if meta else "cpu")
            with torch.random.fork_rng(devices=[]), device:
                torch.manual_seed(3)
                network = _Network()
            network.register_forward_pre_hook(
                lambda _, args: forwards.append(tuple(args[0].shape[:2]))
            )
            return network

        def forward_batch(self, mode: int, inputs: list[Row]) -> list[Tensor]:
            return list(self.model(torch.cat([row["x"] for row in inputs])).split(1))

        def _padding(self, mode: int) -> Row:
            return Row(x=torch.zeros(1, 1, 4, device=self.device))

        async def embed(self, x: Tensor) -> Tensor:
            return await self._forward(x.shape[1], Row(x=x))

    class _Check(Entry):
        toy: ActorName[_Toy] = Binding("toy", _Toy)
        root: str

        async def main(self) -> None:
            rt, toy = current(), self.toy.get()
            me = rt.world.rank
            rng = torch.Generator().manual_seed(11)
            xs = [torch.randn(1, 2 + i % 2, 4, generator=rng) for i in range(6)]
            # Requests from rank 0 only, then from both ranks in other numbers,
            # then again after the shards slept on the host.
            plan = ([0, 1], []), ([2, 3, 4], [5]), ([5], [0, 1, 2])
            seen = []
            for phase, requests in enumerate(plan):
                if phase == 2:
                    async with rt.placement("rest"):
                        pass
                mine = requests[me]
                outputs = await asyncio.gather(*(toy.embed(xs[i]) for i in mine))
                for i, output in zip(mine, outputs, strict=True):
                    seen.append((i, (await host(output)).tolist()))
                await rt.world.entries.barrier()
            Path(self.root, f"seen-{rt.world.size}-{me}.json").write_text(
                json.dumps({"seen": seen, "forwards": forwards})
            )

    def rank(root: str, world: int) -> None:
        """One rank of the toy job. The launcher's environment says which."""
        torch.set_num_threads(1)
        Runtime(
            device="cpu",
            actors={
                "toy": _Toy(
                    loader=ModelLoader(pretrained_model_id="toy", dtype=torch.float32),
                    seed_checkpoint=Path(root, "seed"),
                    micro_batch_size=2,
                )
            },
            sharded=("toy",) if world > 1 else (),
            placements={"rest": {}},
            entry=_Check(root=root),
            batch_wait_seconds=0.05,
            collective_timeout_seconds=60,
        ).run()

    def two_ranks(root: str) -> list[dict[str, Any]]:
        """Plain processes that are only joined: a rank that loses its peer ends by itself."""
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        launcher = {"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)}  # fmt: skip
        processes = [
            subprocess.Popen(
                [sys.executable, "-m", MODULE, root],
                env=os.environ | launcher | {"RANK": str(i), "LOCAL_RANK": str(i)},
            )
            for i in range(2)
        ]
        codes = [process.wait() for process in processes]
        assert codes == [0, 0], codes
        return [json.loads(Path(root, f"seen-2-{i}.json").read_text()) for i in range(2)]  # fmt: skip

    if len(sys.argv) > 1:
        rank(sys.argv[1], 2)
        sys.exit()

    with TemporaryDirectory(ignore_cleanup_errors=True) as root:
        # Without a mesh: a full copy, local batches, no seed.
        rank(root, 1)
        alone = json.loads(Path(root, "seen-1-0.json").read_text())
        reference = dict(alone["seen"])
        assert len(reference) == 6 and not Path(root, "seed").exists()

        sharded = two_ranks(root)
        for record in sharded:
            for i, output in record["seen"]:
                torch.testing.assert_close(
                    torch.tensor(output),
                    torch.tensor(reference[i]),
                    rtol=1e-6,
                    atol=1e-7,
                )
        # Every launch is one forward on both members. Rank 1 had no request
        # in the first phase and forwarded a padding input of one token twice.
        counts = [len(record["forwards"]) for record in sharded]
        assert counts[0] == counts[1] >= 6, counts
        assert sharded[1]["forwards"][:2] == [[1, 1], [1, 1]], sharded[1]["forwards"]
    print(
        "[green]sharded frozen network: two ranks equal the full copy, idle "
        "members forward padding, the shards sleep and wake[/green]"
    )
