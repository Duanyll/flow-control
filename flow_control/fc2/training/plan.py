"""Turn a ranked prompt batch into optimizer updates that every entry agrees on."""

from collections.abc import AsyncIterator, Mapping
from typing import Any

import torch

from flow_control.fc2.rollouts import rollout_seed
from flow_control.fc2.runtime import Row, current

from .dynamics.base import BaseRolloutDynamics
from .update import Microbatch, Update


async def rollout_update(
    dynamics: BaseRolloutDynamics,
    ranked: list[Row],
    total: int,
    *,
    seed: int,
    step: int,
    micro_batch: int,
    state: Mapping[str, Any],
) -> Update:
    """One update over every training row of this entry's ranked candidates.

    `total` counts the rows the whole batch returned. Every training row
    carries its candidate's full `loss_weight`, and an update's loss is the
    mean of `loss_weight * loss` over its training rows on all entries, rows
    of zero-weight candidates counted but not forwarded. Every entry makes
    this call.
    """
    entries = current().world.entries
    rows: list[Row] = []
    for row in ranked:
        identity = rollout_seed(seed, step, row["key"], "expand")
        expanded = dynamics.expand(row, torch.Generator().manual_seed(identity))
        share = row.get("loss_weight", 1.0) / len(expanded)
        rows.extend(item | {"loss_weight": share} for item in expanded)
    counts = await entries.gather("training_rows", len(rows))
    rounds = max(1, (max(counts) + micro_batch - 1) // micro_batch)

    async def microbatches() -> AsyncIterator[Microbatch]:
        group = dynamics.dit.get().shard_group
        shard = group.size() if group is not None else 1
        leader = entries.rank // shard * shard
        replica_rows = max(counts[leader : leader + shard])
        for start in range(0, rounds * micro_batch, micro_batch):
            chunk = rows[start : start + micro_batch]
            # One graph per empty replica. Other shards join passively.
            padding = entries.rank == leader and start >= replica_rows
            yield Microbatch(chunk, padding=padding)

    return Update(microbatches(), seed, step, entries.size / total, rounds, state)
