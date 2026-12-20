"""Put the weights of a training snapshot into an actor that does not train."""

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.distributed.checkpoint as dcp
from torch import Tensor
from torch.distributed.checkpoint.metadata import TensorStorageMetadata
from torch.distributed.tensor import DTensor, distribute_tensor

from flow_control.fc2.models import VariantsMixin
from flow_control.fc2.runtime import current, op
from flow_control.utils.logging import get_logger

from . import manifest, single

logger = get_logger(__name__)

_PARAMETERS = "parameters."  # `LearnableMixin.state_dict` keeps the weights there


def _declaration(config: Mapping[str, Any]) -> dict[str, Any]:
    """What lays out an actor's mutable weights, one item per variant. `learn`
    is left out: it belongs to the run that trained them."""
    fields = {k: v for k, v in config.items() if k not in ("learn", "variants")}
    return fields | {f"variants.{k}": v for k, v in config["variants"].items()}


def _expected(
    model: VariantsMixin,
    source: Path,
    variants: Mapping[str, Any],
    sizes: Mapping[str, torch.Size],
) -> dict[str, Tensor]:
    """The mutable weights of `model`, once the snapshot is known to hold
    exactly them. Nothing is written before this returns."""
    declared, saved = _declaration(model.variant_config()), _declaration(variants)
    changed = sorted(
        key
        for key in declared.keys() | saved.keys()
        if declared.get(key) != saved.get(key)
    )
    if changed:
        raise ValueError(
            f"Snapshot {source} was not saved from the declaration of actor "
            f"{model.name!r}: {changed} differ"
        )
    weights = model.checkpoint_weights()
    reshaped = [
        name
        for name, weight in weights.items()
        if name in sizes and sizes[name] != weight.shape
    ]
    if sizes.keys() != weights.keys() or reshaped:
        raise ValueError(
            f"Snapshot {source} does not hold the weights of actor {model.name!r}: "
            f"missing {sorted(weights.keys() - sizes.keys())[:3]}, "
            f"unexpected {sorted(sizes.keys() - weights.keys())[:3]}, "
            f"of another shape {reshaped[:3]}"
        )
    return weights


def _shard(value: Tensor, like: Tensor) -> Tensor:
    """This rank's part of a dense saved tensor, laid out as `like`."""
    if not isinstance(like, DTensor):
        return value
    # Without a source rank every rank cuts its own shard and none communicates.
    return distribute_tensor(
        value.to(like.device, like.dtype),
        like.device_mesh,
        like.placements,
        src_data_rank=None,
    )


@op.world
def load_weights(actor: str, path: str) -> None:
    """Replace the mutable weights of `actor` with those of the snapshot at
    `path`, a `.pt` file or a snapshot directory, on every rank that hosts it.

    Entries call `load_snapshot`, which agrees on `path` first.
    """
    rt = current()
    model = rt.actors[actor]
    if not isinstance(model, VariantsMixin):
        raise TypeError(f"Actor {actor!r} has no variant weights to load")
    if rt.world.rank not in rt.targets(model):
        return
    # The replicas of a mesh hold one set of weights: none may sleep through this.
    rt.require(model, whole=True)
    source = Path(path)
    if source.suffix == ".pt":
        state = single.read(source)["model"]
        saved = state["parameters"]
        sizes = {name: value.shape for name, value in saved.items()}
        weights = _expected(model, source, state["variants"], sizes)
        with torch.no_grad():
            for name, weight in weights.items():
                weight.copy_(_shard(saved[name], weight))
    else:
        reader = dcp.FileSystemReader(source)
        sizes = {
            key.removeprefix(_PARAMETERS): stored.size
            for key, stored in reader.read_metadata().state_dict_metadata.items()
            if key.startswith(_PARAMETERS) and isinstance(stored, TensorStorageMetadata)
        }
        weights = _expected(model, source, manifest.header(source)["variants"], sizes)
        # Every rank of the mesh is here, with or without an entry, and nothing
        # else runs on its device thread. `world.checkpoint_group` spans the
        # entry ranks only, and the upload of a save may be using it.
        group = model.mesh_group
        try:
            dcp.load(
                {"parameters": weights},
                storage_reader=reader,
                process_group=group,
                no_dist=group is None,
            )
        except dcp.CheckpointException as error:
            raise RuntimeError(f"Cannot load {source} into {actor!r}") from error
    model.weights_changed()
    logger.info("Loaded %s into %r", source, actor)


async def load_snapshot(actor: str, path: Path | str) -> None:
    """Replace the mutable weights of `actor` with those of a training snapshot:
    its trainable parameters, variant copies, EMA weights and EMA counters.

    `path` is a `.pt` file, a snapshot directory, or a checkpoint root, of
    which the newest committed snapshot is taken (the final one, if any). The
    entry leader reads the filesystem and every rank loads what it found. The
    snapshot must come from the actor's own `type`, `loader`, `trainable` and
    `variants`; anything else raises before a weight is written, and inside
    the world operation that ends the job. A path that names no snapshot
    raises `FileNotFoundError` on every entry and changes nothing.

    Every entry awaits this from the task that makes its world calls, under a
    placement that wakes the actor on every rank that is to sample with the
    new weights: an unsharded copy asleep on a rank keeps its old weights, and
    a mesh must be awake as a whole. An optimizer of the actor keeps its
    state, so a training run resumes through `Checkpoint.restore` instead.

    The load takes one place in the order all ranks share, so each forward of
    the actor runs entirely on the old or entirely on the new weights. Work
    that spans several forwards does not: drain it first, on every entry. A
    sampling call in flight finishes its trajectory on the new weights, and an
    update in flight steps weights its forwards did not see. While a rank
    reads, its device thread serves nothing else: a sharded forward that
    another task launches meanwhile keeps the other members of its shard
    waiting, and `collective_timeout_seconds` counts that wait.
    """
    entries = current().world.entries
    found = None
    if entries.rank == 0:
        try:
            chosen = await asyncio.to_thread(manifest.resolve, Path(path))
            found = {"path": str(chosen)}
        except FileNotFoundError as error:
            found = {"error": str(error)}
    # Every entry raises what the leader saw, or loads what it chose.
    shared = (await entries.gather("load_snapshot", found))[0]
    if "error" in shared:
        raise FileNotFoundError(shared["error"])
    await load_weights(actor, shared["path"])


if __name__ == "__main__":
    # A toy DiT trained for two updates. A fresh actor without `learn` gives
    # the trained outputs of every variant once it loads the `.pt` file, the
    # root or a snapshot directory, and refuses another declaration.
    import tempfile
    from typing import ClassVar, Literal

    from rich import print
    from torch import nn

    from flow_control.fc2.models import (
        DenseDiT,
        DiT,
        EmaVariant,
        Learning,
        LoRAVariant,
        ModelLoader,
    )
    from flow_control.fc2.runtime import ActorName, Binding, Entry, Row, Runtime
    from flow_control.fc2.training.checkpoint import Checkpoint

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def forward(self, x: Tensor) -> Tensor:
            return x + self.proj(x)

    class _Toy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = _Block()

        def forward(self, x: Tensor) -> Tensor:
            return self.block(x)

    class _ToyDiT(DenseDiT):
        type: Literal["toy"] = "toy"
        block_classes: ClassVar[tuple[str, ...]] = ("_Block",)

        def model_class(self) -> "type[Any]":  # `type` is a field in this body
            return _Toy

        def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(5)
                return _Toy()

        def _layout(self, row: Row) -> tuple:
            return (id(row),)

        def _padding(self) -> Row:
            return Row(image_size=(16, 32), sigma=0.5, noisy_latents=torch.zeros(1, 4))

        def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
            return self.selected_model(x)

    row = Row(
        image_size=(16, 32),
        sigma=0.5,
        noisy_latents=torch.randn(1, 4, generator=torch.Generator().manual_seed(1)),
    )
    names = ("default", "ema", "base")

    async def outputs(actor: DiT) -> Tensor:
        return torch.cat([await actor.velocity(row, variant=name) for name in names])

    class _Train(Entry):
        policy: ActorName[DiT] = Binding("policy", DiT)
        root: Path

        async def main(self) -> list[Tensor]:
            actor, trained = self.policy.get(), []
            saves: tuple[tuple[Checkpoint, manifest.Tier], ...] = (
                (Checkpoint(path=self.root / "run"), "archival"),
                (Checkpoint(path=self.root / "one.pt"), "rolling"),
            )
            for step, (checkpoint, tier) in enumerate(saves, start=1):
                output = await actor.velocity(row, grad=True)
                await actor.backward(output.square().mean())
                await actor.step()
                upload = await checkpoint.save(actor, {}, step, {}, tier)
                if upload is not None:
                    await upload
                trained.append(await outputs(actor))
            # The newest snapshot of the root holds the second update as well.
            upload = await saves[0][0].save(actor, {}, 2, {}, "final")
            assert upload is not None
            await upload
            return trained

    class _Load(Entry):
        policy: ActorName[DiT] = Binding("policy", DiT)
        sources: tuple[Path, ...]

        async def main(self) -> list[Tensor]:
            loaded = [await outputs(self.policy.get())]
            for source in self.sources:
                await load_snapshot(self.policy.name, source)
                loaded.append(await outputs(self.policy.get()))
            return loaded

    def run(entry: Entry, rank: int = 2, learn: Learning | None = None) -> Any:
        policy = _ToyDiT(
            loader=ModelLoader(pretrained_model_id="toy", dtype=torch.float32),
            variants={
                "default": LoRAVariant(rank=rank, init="gaussian"),
                "ema": EmaVariant(decay=0.5),
            },
            learn=learn,
        )
        return Runtime(actors={"policy": policy}, entry=entry, device="cpu").run()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        first, second = run(_Train(root=root), learn=Learning())
        sources = (root / "one.pt", root / "run" / "step_0000001", root / "run")
        fresh, *loaded = run(_Load(sources=sources))
        for got, expected in zip(loaded, (second, first, second), strict=True):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
        assert not torch.equal(first, second) and not torch.equal(fresh, first)
        torch.testing.assert_close(fresh[2], second[2], rtol=0, atol=0)  # the base
        missing = _Load(sources=(root / "none",))
        for entry, rank, error, text in (
            (_Load(sources=sources), 3, ValueError, "['variants.default'] differ"),
            (missing, 2, FileNotFoundError, "Not an FC2 checkpoint"),
        ):
            try:
                run(entry, rank)
            except error as raised:
                assert text in str(raised), raised
            else:
                raise AssertionError(f"loaded {entry.sources} into a rank {rank} LoRA")
    print("[green].pt file, snapshot directory and root load; mismatches raise[/green]")
