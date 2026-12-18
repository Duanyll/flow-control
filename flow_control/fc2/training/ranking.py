"""Exchange only the numeric columns needed to rank a variable number of rows."""

import asyncio

import torch
import torch.distributed as dist
from torch import Tensor

from flow_control.fc2.rollouts import BaseRolloutProgram, RewardBatch
from flow_control.fc2.runtime import Row, current
from flow_control.fc2.runtime.world import Group


def _gather(entries: Group, table: Tensor) -> tuple[Tensor, list[int]]:
    sizes = [torch.empty((), dtype=torch.long) for _ in entries.ranks]
    dist.all_gather(sizes, torch.tensor(len(table)), group=entries.control_group)
    counts = [int(size) for size in sizes]
    if not max(counts):
        return table, counts
    # Gloo needs equal input sizes. Discard padding before computing statistics.
    local = table.new_zeros(max(counts), table.size(1))
    local[: len(table)] = table
    parts = [torch.empty_like(local) for _ in counts]
    dist.all_gather(parts, local, group=entries.control_group)
    return torch.cat([part[:n] for part, n in zip(parts, counts, strict=True)]), counts


async def rank_rows(
    program: BaseRolloutProgram, rows: list[Row]
) -> tuple[list[Row], list[int], RewardBatch]:
    entries = current().world.entries
    fields = program.advantage_fields
    weights = program.weights
    width = 1 + len(weights) + len(fields)
    columns = []
    for row in rows:
        reward = row["reward"]
        values = reward if isinstance(reward, tuple) else (reward,)
        if len(values) != len(weights):
            raise ValueError(
                f"Expected {len(weights)} reward components, got {len(values)}"
            )
        columns.append((row["prompt_id"], *values, *(row[name] for name in fields)))
    table = torch.tensor(columns, dtype=torch.float32).reshape(-1, width)
    counts = [len(rows)]
    if entries.size > 1:
        table, counts = await asyncio.to_thread(_gather, entries, table)
    if not len(table):
        raise ValueError(
            "Rollout program returned no training rows across the entire batch"
        )
    start = sum(counts[: entries.rank])
    batch = RewardBatch(
        rewards=table[:, 1 : 1 + len(weights)],
        weights=torch.tensor(weights, dtype=torch.float32),
        prompt_ids=table[:, 0].long(),
        fields={name: table[:, i] for i, name in enumerate(fields, 1 + len(weights))},
    )
    result = program.advantages(batch)
    if result.values.shape != (len(table),):
        raise ValueError("Expected one advantage for every returned training row")
    # Skip excluded forwards entirely. Even a zero multiplier can propagate a
    # non-finite gradient. Keep the original batch length for loss scaling.
    if result.loss_weights is not None:
        counts = [
            int(chunk.count_nonzero()) for chunk in result.loss_weights.split(counts)
        ]
    ranked = []
    for i, row in enumerate(rows, start):
        weight = (
            float(result.loss_weights[i]) if result.loss_weights is not None else 1.0
        )
        if not weight:
            continue
        ranked.append(
            row | {"advantage": float(result.values[i]), "loss_weight": weight}
        )
    return ranked, counts, batch
