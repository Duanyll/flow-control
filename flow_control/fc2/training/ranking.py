"""Exchange only the numeric columns needed to rank a variable number of rows."""

import torch

from flow_control.fc2.rollouts import BaseRolloutProgram, RewardBatch
from flow_control.fc2.runtime import Row, current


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
    parts = await entries.gather("rewards", table)
    counts = [len(part) for part in parts]
    table = torch.cat(parts)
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
