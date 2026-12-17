"""DiT actor lifecycle and the named sampling coroutine bound to it."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import ClassVar

import torch
from pydantic import PositiveInt
from torch import Tensor, nn

from flow_control.fc2.runtime import ActorName, Config, Row, current, op, rpc
from flow_control.fc2.samplers import Grid, Sampler
from flow_control.utils.upcasting import cast_trainable_parameters

from .learning import LearnableMixin
from .loader import ModelLoader
from .parallelize import ensure_seed, shard


class DiT(LearnableMixin):
    loader: ModelLoader
    seed_checkpoint: Path | None = None
    micro_batch_size: PositiveInt = 1
    condition_keys: ClassVar[frozenset[str]] = frozenset()

    def build_model(self, meta: bool) -> nn.Module:
        raise NotImplementedError

    def _build(self, meta: bool = False) -> nn.Module:
        model = self._model = self.build_model(meta).requires_grad_(self.trainable)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(
                self.learn.seed if self.learn else 0
            )
            self._realize(torch.device("meta" if meta else "cpu"))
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
        group = current().world.control_group
        assert group is not None
        # DCP loads into a caller-provided key set. Keep the entire declaration
        # as one value so a removed slot is detected too.
        signature = json.dumps(self.variant_config(), sort_keys=True)
        ensure_seed(path, signature, self._build, group)
        self._model = None
        self._full.clear()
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
        self._ema_tensors.clear()
        self.model.cpu()

    def close(self) -> None:
        self._release_training()
        self._tail = None
        self._ema_tensors.clear()
        self._full.clear()
        self._model = None

    async def velocity(
        self, row: Row, *, variant: str = "default", grad: bool = False
    ) -> Tensor:
        return await self._velocity((self.resolve(variant), grad), row)

    @op.batch(limit="micro_batch_size", sharded=True)
    def _velocity(self, key: tuple[str, bool], rows: list[Row]) -> list[Tensor]:
        variant, grad = key
        if grad and self._optimizer is None:
            raise RuntimeError(f"Actor {self.name!r} is not ready to train")
        if self.model.training != grad:
            self.model.train(grad)
        with self.use_variant(variant), torch.set_grad_enabled(grad):
            return self.forward_batch(rows)

    def forward_batch(self, rows: list[Row]) -> list[Tensor]:
        """One fp32 velocity per input, in request order. May issue several forwards."""
        raise NotImplementedError


class Sampling(Config):
    """Bind a serializable trajectory to an actor by name at the call site."""

    dit: ActorName[DiT]
    sampler: Sampler = Grid()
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
