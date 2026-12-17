"""One actor per DiT. Training and an exported sampler share the velocity op."""

from __future__ import annotations

from functools import partial
from typing import ClassVar

import torch
from pydantic import PositiveInt
from torch import Tensor

from flow_control.fc2.runtime import ActorName, Config, Row, op, rpc
from flow_control.fc2.samplers import Grid, Sampler

from .learning import LearnableMixin


class DiT(LearnableMixin):
    micro_batch_size: PositiveInt = 1
    condition_keys: ClassVar[frozenset[str]] = frozenset()

    def sample_inputs(self, sampler: Sampler, row: Row) -> tuple[Sampler, Row]:
        if "image_size" not in row:
            raise ValueError(
                "DiT.sample needs image_size=(height, width) in pixels to position the latent tokens"
            )
        fields = (
            {"image_size", "noisy_latents"} | self.condition_keys | sampler.extra_inputs
        )
        return sampler, row.pick(*fields)

    @rpc(inputs="sample_inputs")
    async def sample(self, sampler: Sampler, row: Row) -> Row:
        run = sampler.start(partial(self.velocity, "sample"))
        return Row(latents=await run(row))

    @op.batch(limit="micro_batch_size")
    def velocity(self, mode: str, rows: list[Row]) -> list[Tensor]:
        if mode not in {"train", "sample"}:
            raise ValueError(f"Unknown DiT velocity mode {mode!r}")
        training = mode == "train"
        if training and self._optimizer is None:
            raise RuntimeError(f"Actor {self.name!r} is not ready to train")
        if self.model.training != training:
            self.model.train(training)
        with torch.set_grad_enabled(training):
            return self.forward_batch(mode, rows)

    def forward_batch(self, mode: str, rows: list[Row]) -> list[Tensor]:
        """One fp32 velocity per input, in request order. May issue several forwards."""
        raise NotImplementedError


class Sampling(Config):
    """Bind a serializable trajectory to an actor by name at the call site."""

    dit: ActorName[DiT]
    sampler: Sampler = Grid()

    async def __call__(self, row: Row) -> Row:
        return await self.dit.get().sample(self.sampler, row)
