"""One optimizer update shared by supervised and rollout objectives."""

import asyncio
import math
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from flow_control.fc2.models import DiT
from flow_control.fc2.runtime import Row, current, host


@dataclass(frozen=True, slots=True)
class LossOutput:
    loss: Tensor
    """0-dim, attached to the graph."""
    metrics: Mapping[str, Tensor] = field(default_factory=dict)
    """0-dim detached values on the loss's device. An update reports the mean
    of each over the rows it trained on."""


@dataclass(frozen=True, slots=True)
class Microbatch:
    rows: list[Row]
    padding: bool = False


@dataclass(frozen=True)
class Update:
    """The local share of one optimizer update. Every entry executes the same
    number of rounds."""

    rows: AsyncIterator[Microbatch]
    seed: int
    epoch: int
    """The epoch of a supervised update, the prompt batch of a rollout update."""
    loss_scale: float
    """The entry count over the rows of this update on all entries. Gradient
    reduction averages over the entries, so the update's loss is the mean of
    `loss_weight * loss` over those rows."""
    rounds: int
    state: Mapping[str, Any] = field(default_factory=dict)
    """What the dynamics carries between prompt batches, as of this update."""
    batch_rows: int | None = None
    """Training rows of one pass over the prompt batch, on all entries and with
    zero-weight rows. None outside rollout training."""
    train_batch_size: int | None = None
    """The rows per update a rollout entry asked for. The last update of a pass
    holds what is left of `batch_rows`."""
    last: bool = True
    """Nothing else trains on this prompt batch after this update."""


def weighted_sum(rows: list[Row], losses: list[Tensor]) -> Tensor:
    """Scale the entire loss, including any trust region term."""
    return torch.stack(
        [
            loss * row.get("loss_weight", 1.0)
            for row, loss in zip(rows, losses, strict=True)
        ]
    ).sum()


def _reduce(parts: list[dict[str, Any]]) -> dict[str, float]:
    """The same global loss and metric means on every entry."""
    result = {"loss": sum(part["loss"] for part in parts) / len(parts)}
    trained = max(1, sum(part["count"] for part in parts))
    names = sorted({name for part in parts for name in part["metrics"]})
    if "loss" in names:
        raise ValueError(
            "A loss metric named 'loss' would replace the update's global loss; "
            "report a training row's own loss as 'item_loss'"
        )
    for name in names:
        result[name] = sum(part["metrics"].get(name, 0.0) for part in parts) / trained
    return result


async def optimize(
    model: DiT, batch: Update, loss: Callable[[Row], Coroutine[Any, Any, LossOutput]]
) -> dict[str, float]:
    """Run every round of one update, then step the optimizer.

    Returns the global `loss`, the mean of every metric over the rows that
    were trained on and the step's `grad_norm` and `lr`, the same values on
    every entry.
    """
    entries = current().world.entries
    zero = torch.zeros((), device=model.device, dtype=torch.float32)
    total = zero
    sums: dict[str, Tensor] = {}
    count = 0
    remaining = batch.rounds
    async for micro in batch.rows:
        remaining -= 1
        value = zero
        if micro.padding and not micro.rows:
            value = await model.padding_loss()
        elif micro.rows:
            # One shared forward may produce several velocities. Its whole graph
            # must be consumed by a single backward, even with nested predictions.
            async with asyncio.TaskGroup() as tasks:
                jobs = [tasks.create_task(loss(row)) for row in micro.rows]
            outputs = [job.result() for job in jobs]
            value = weighted_sum(micro.rows, [output.loss for output in outputs])
            # An empty replica runs one real row to populate its backward graph.
            # Keep a zero contribution even if the placeholder loss is NaN.
            if micro.padding:
                value = value[None][:0].sum()
            else:
                value = value * batch.loss_scale
                count += len(outputs)
                for name, metric in (m for o in outputs for m in o.metrics.items()):
                    sums[name] = sums.get(name, zero) + metric.detach().float()
        total = total + value.detach()
        await model.backward(value, sync=remaining == 0)
    names = sorted(sums)
    local = (await host(torch.stack([total, *(sums[name] for name in names)]))).tolist()
    metrics = dict(zip(names, local[1:], strict=True))
    result = _reduce(
        await entries.gather(
            "update", {"loss": local[0], "count": count, "metrics": metrics}
        )
    )
    if not math.isfinite(result["loss"]):
        raise FloatingPointError(
            f"Non-finite train/loss {result['loss']} before optimizer step"
        )
    for name, value in (await model.step()).items():
        result[name] = float(await host(value))
    return result
