"""DiT actor lifecycle and the named sampling coroutine bound to it."""

from __future__ import annotations

import json
from abc import abstractmethod
from functools import partial
from itertools import groupby
from pathlib import Path
from typing import Any, ClassVar

import torch
import torch.distributed as dist
from pydantic import PositiveInt
from torch import Tensor, nn

from flow_control.fc2.runtime import ActorName, Config, Row, op, rpc
from flow_control.fc2.samplers import GridSampler, Sampler
from flow_control.utils.upcasting import cast_trainable_parameters

from .learning import LearnableMixin
from .loader import ModelLoader
from .parallelize import ensure_seed, shard


class DiT(LearnableMixin):
    loader: ModelLoader
    seed_checkpoint: Path | None = None
    micro_batch_size: PositiveInt = 1
    condition_keys: ClassVar[frozenset[str]] = frozenset()

    def _build(self, meta: bool = False) -> nn.Module:
        model = self.build_model(self.loader, meta).requires_grad_(self.trainable)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(
                self.learn.seed if self.learn else 0
            )
            self.install_variants(model, meta)
        if self.learn and self.learn.trainable_dtype is not None:
            cast_trainable_parameters(model, self.learn.trainable_dtype)
        return model

    def load(self) -> None:
        mesh = self.mesh
        if mesh is None:
            self._build()
            return
        path = self.seed_checkpoint
        if path is None:
            raise ValueError(f"Sharded actor {self.name!r} requires seed_checkpoint")
        # A placement can load this actor while the previous step is still
        # uploading. Seed I/O is synchronous in the placement sequence.
        group = self.mesh_group
        assert group is not None
        # DCP loads into a caller-provided key set. Keep the entire declaration
        # as one value so a removed slot is detected too.
        signature = json.dumps(self.variant_config(), sort_keys=True)
        ensure_seed(path, signature, self._build, group)
        self._weights = None
        model = self._build(meta=True)
        shard(model, mesh, self.device, group, path, signature)

    def wake(self, use: str) -> None:
        if use not in {"default", "sample", "train"}:
            raise ValueError(f"Unknown model use {use!r} for actor {self.name!r}")
        if use == "train" and self.learn is None:
            raise ValueError(f"Actor {self.name!r} requires 'learn' to train")
        if use == "sample":
            self._park_training()
        self.model.to(self.device)
        if use != "sample":
            self._enable_training(self.model)

    def sleep(self) -> None:
        self._park_training()
        self.model.cpu()

    def close(self) -> None:
        self._release_training()
        self._tail = None
        self._weights = None

    async def velocity(
        self, row: Row, *, variant: str = "default", grad: bool = False
    ) -> Tensor:
        return await self._velocity((self.resolve(variant), grad), row)

    async def padding_loss(self) -> Tensor:
        """An empty replica still needs a gradient graph for its reduction."""
        output = await self._velocity((self.resolve("default"), True), None)
        return output[:0].sum()

    @op.batch(limit="micro_batch_size", sharded=True)
    def _velocity(self, key: tuple[str, bool], rows: list[Row | None]) -> list[Tensor]:
        variant, grad = key
        if grad and self._optimizer is None:
            raise RuntimeError(f"Actor {self.name!r} is not ready to train")
        if self.model.training != grad:
            self.model.train(grad)
        with self.use_variant(variant), torch.set_grad_enabled(grad):
            return self.forward_batch(
                [self._padding() if row is None else row for row in rows]
            )

    @abstractmethod
    def _padding(self) -> Row:
        """A minimal valid row for an otherwise idle shard member."""

    @abstractmethod
    def forward_batch(self, rows: list[Row]) -> list[Tensor]:
        """One fp32 velocity per input, in request order. May issue several forwards."""


class DenseDiT(DiT):
    """Group compatible rows into dense tensors and align forwards within a shard."""

    @abstractmethod
    def model_class(self) -> type[Any]:
        """Import the concrete diffusers model only when loading this actor."""

    def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
        cls = self.model_class()
        model = loader.skeleton(cls) if meta else loader.build(cls)
        if self.learn and self.learn.gradient_checkpointing:
            model.enable_gradient_checkpointing(self.pinned_checkpoint())
        return model

    @abstractmethod
    def _layout(self, row: Row) -> tuple:
        """Two rows can share a forward when these keys match."""

    @abstractmethod
    def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
        """Evaluate one dense batch. Sigma is in fp32, x in the model dtype."""

    def forward_batch(self, rows: list[Row]) -> list[Tensor]:
        groups = [list(group) for _, group in groupby(rows, key=self._layout)]
        shard_group = self.shard_group
        count = len(groups)
        if shard_group is not None:
            length = torch.tensor(count, device=self.device)
            dist.all_reduce(length, op=dist.ReduceOp.MAX, group=shard_group)
            count = int(length.item())
        outputs = []
        dtype = next(self.selected_model.parameters()).dtype
        for i in range(count):
            batch = groups[i] if i < len(groups) else [self._padding()]
            x = _batch(batch, "noisy_latents", dtype)
            if self._tail is not None and torch.is_grad_enabled():
                x = x + self._tail.to(dtype)
            y = self._predict(batch, x, _times(batch, x.device)).float()
            if shard_group is not None and torch.is_grad_enabled():
                # Keep every rank's backward in reverse launch order. An empty
                # sum is zero even if the padding output would have been NaN.
                self._tail = y[:0].sum()
            if i < len(groups):
                outputs.extend(y.split(1))
        return outputs


def _batch(rows: list[Row], key: str, dtype: torch.dtype) -> Tensor:
    values = [row[key] for row in rows]
    return (torch.cat(values) if len(values) > 1 else values[0]).to(dtype=dtype)


def _times(rows: list[Row], device: torch.device) -> Tensor:
    times = [row["sigma"] for row in rows]
    if any(isinstance(t, Tensor) for t in times):
        return torch.stack(
            [
                torch.as_tensor(t, device=device, dtype=torch.float32).reshape(())
                for t in times
            ]
        )
    return torch.tensor(times, dtype=torch.float32).to(device, non_blocking=True)


class Sampling(Config):
    """Bind a serializable trajectory to an actor by name at the call site."""

    dit: ActorName[DiT]
    sampler: Sampler = GridSampler()
    variant: str = "default"

    def project(self, row: Row) -> tuple[Row]:
        if "image_size" not in row:
            raise ValueError(
                "Sampling needs image_size=(height, width) in pixels to position the latent tokens"
            )
        fields = (
            {"image_size", "noisy_latents"}
            | self.dit.get().condition_keys
            | self.sampler.extra_inputs
        )
        return (row.pick(*fields),)

    @rpc(on="dit", inputs="project")
    async def __call__(self, row: Row) -> Row:
        velocity = partial(self.dit.get().velocity, variant=self.variant)
        run = self.sampler.start(velocity)
        return Row(latents=await run(row))
