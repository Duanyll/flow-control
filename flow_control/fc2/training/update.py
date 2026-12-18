"""One optimizer update shared by supervised and rollout objectives."""

import math
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from flow_control.fc2.models import DiT
from flow_control.fc2.runtime import Row, current, host


@dataclass(frozen=True, slots=True)
class Microbatch:
    rows: list[Row]
    padding: bool = False


@dataclass(frozen=True)
class Update:
    """The local share of an update. Every entry executes the same number of rounds."""

    rows: AsyncIterator[Microbatch]
    seed: int
    epoch: int
    loss_scale: float
    rounds: int


def weighted_sum(rows: list[Row], losses: list[Tensor]) -> Tensor:
    """Scale the entire loss, including any trust region term."""
    return torch.stack(
        [
            loss * row.get("loss_weight", 1.0)
            for row, loss in zip(rows, losses, strict=True)
        ]
    ).sum()


async def optimize(
    model: DiT, batch: Update, loss_sum: Callable[[list[Row]], Awaitable[Tensor]]
) -> float:
    entries = current().world.entries
    zero = torch.zeros((), device=model.device, dtype=torch.float32)
    total = zero
    remaining = batch.rounds
    async for micro in batch.rows:
        remaining -= 1
        loss = zero
        if micro.padding and not micro.rows:
            loss = await model.padding_loss()
        elif micro.rows:
            loss = await loss_sum(micro.rows)
            # An empty replica runs one real row to populate its backward graph.
            # Keep a zero contribution even if the placeholder loss is NaN.
            loss = loss[None][:0].sum() if micro.padding else loss * batch.loss_scale
        total = total + loss.detach()
        # Keep passive shards and online encoders available to other entries
        # until every entry has the graphs it needs to start backward.
        await entries.barrier()
        await model.backward(loss, sync=remaining == 0)
    value = await entries.mean(float(await host(total)))
    if not math.isfinite(value):
        raise FloatingPointError(f"Non-finite train/loss {value} before optimizer step")
    await model.step()
    return value
