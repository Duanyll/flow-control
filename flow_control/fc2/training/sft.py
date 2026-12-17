"""Flow-matching updates on prepared rows, independent of how the rows were made."""

import asyncio
import hashlib
import math
from collections.abc import AsyncIterator
from dataclasses import dataclass
from functools import partial
from typing import Literal

import torch
from pydantic import Field, NonNegativeFloat
from torch import Tensor

from flow_control.fc2.models import DiT
from flow_control.fc2.runtime import ActorName, Config, Row, current, host, upload
from flow_control.fc2.samplers import Model, Prediction
from flow_control.training.weighting import LossWeighting, UniformLossWeighting


@dataclass(frozen=True)
class Update:
    """The local share of one optimizer update, including empty microbatches."""

    rows: AsyncIterator[list[Row]]
    seed: int
    epoch: int
    loss_scale: float


class LogitNormal(Config):
    type: Literal["logit_normal"] = "logit_normal"
    mean: float = 0.0
    std: NonNegativeFloat = 1.0

    def sample(self, generator: torch.Generator) -> Tensor:
        return torch.normal(self.mean, self.std, size=(), generator=generator).sigmoid()


class SFT(Config):
    type: Literal["sft"] = "sft"
    dit: ActorName[DiT]
    timestep: LogitNormal = LogitNormal()
    weighting: LossWeighting = UniformLossWeighting()
    prediction: Prediction = Model()
    cfg_drop_prob: float = Field(default=0.0, ge=0.0, le=1.0)

    def point(self, row: Row, model: DiT, batch: Update) -> Row:
        """Key the draws independently of prefetch order, batch splits and resume."""
        key = row["key"]

        def rng(purpose: str, device: torch.device | str = "cpu") -> torch.Generator:
            identity = f"{batch.seed}:{batch.epoch}:{purpose}:{key}".encode()
            seed = int.from_bytes(hashlib.sha256(identity).digest()[:8], "little")
            return torch.Generator(device=device).manual_seed(seed)

        if self.cfg_drop_prob:
            if "negative" not in row:
                raise ValueError(
                    f"cfg_drop_prob needs negative conditioning for {key!r}. Set save_negative on the processor."
                )
            if torch.rand((), generator=rng("drop")).item() < self.cfg_drop_prob:
                row = row | row["negative"]

        device = model.device
        fields = model.condition_keys | self.prediction.extra_inputs
        conditions = row.pick(*fields).to(device)
        clean = upload(row["clean_latents"], device).float()
        noise = torch.randn(
            clean.shape,
            dtype=torch.float32,
            device=device,
            generator=rng("noise", device),
        )
        # Sigma and loss weighting are CPU scalars. Only the model chooses its
        # forward precision. Noise, interpolation, target and loss stay in fp32.
        sigma = self.timestep.sample(rng("sigma"))
        t = sigma.item()
        return (
            row
            | conditions
            | {
                "clean_latents": clean,
                "noise": noise,
                "sigma": t,
                "noisy_latents": (1 - t) * clean + t * noise,
                "loss_weight": self.weighting.get_weights(sigma).item(),
            }
        )

    async def _loss_sum(self, model: DiT, rows: list[Row], batch: Update) -> Tensor:
        async def loss(row: Row) -> Tensor:
            point = self.point(row, model, batch)
            predict = self.prediction.start(partial(model.velocity, grad=True))
            velocity = await predict(point)
            target = point["noise"] - point["clean_latents"]
            return (velocity.float() - target).square().mean() * point["loss_weight"]

        # One shared forward may produce several velocities. Its whole graph
        # must be consumed by a single backward, even with nested predictions.
        async with asyncio.TaskGroup() as tasks:
            jobs = [tasks.create_task(loss(row)) for row in rows]
        return torch.stack([job.result() for job in jobs]).sum()

    async def update(self, batch: Update) -> float:
        model = self.dit.get()
        world = current().world
        zero = torch.zeros((), device=model.device, dtype=torch.float32)
        total = zero
        async for rows in batch.rows:
            loss = (
                await self._loss_sum(model, rows, batch) * batch.loss_scale
                if rows
                else zero
            )
            total = total + loss.detach()
            # An empty rank must keep serving its peers' sharded forward calls
            # before backward consumes the graphs from this microbatch.
            await world.barrier()
            await model.backward(loss)
        value = await world.mean(float(await host(total)))
        if not math.isfinite(value):
            raise FloatingPointError(
                f"Non-finite train/loss {value} before optimizer step"
            )
        await model.step()
        return value
