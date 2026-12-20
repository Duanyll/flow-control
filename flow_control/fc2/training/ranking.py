"""Exchange only the numeric columns needed to rank a variable number of rows."""

from dataclasses import dataclass

import torch

from flow_control.fc2.rollouts import Advantages, BaseRolloutProgram, RewardBatch
from flow_control.fc2.runtime import Row, current


@dataclass(frozen=True)
class Ranking:
    rows: list[Row]
    """This entry's rows to train on, each with `advantage` and `loss_weight`."""
    counts: list[int]
    """Rows to train on per entry."""
    batch: RewardBatch
    """Every row the programs returned, in entry order."""
    advantages: Advantages
    """One value per row of `batch`, including rows that are not trained on."""


async def rank_rows(program: BaseRolloutProgram, rows: list[Row]) -> Ranking:
    entries = current().world.entries
    fields = program.advantage_fields
    weights = program.weights
    width = 1 + 2 * len(weights) + len(fields)
    columns = []
    for row in rows:
        reward = row["reward"]
        values = reward if isinstance(reward, tuple) else (reward,)
        raw = row.get("reward_raw", values)
        if len(values) != len(weights) or len(raw) != len(weights):
            raise ValueError(
                f"Expected {len(weights)} reward components, got {len(values)}"
            )
        scalars = (row[name] for name in fields)
        columns.append((row["prompt_id"], *values, *raw, *scalars))
    table = torch.tensor(columns, dtype=torch.float32).reshape(-1, width)
    parts = await entries.gather("rewards", table)
    counts = [len(part) for part in parts]
    table = torch.cat(parts)
    if not len(table):
        raise ValueError(
            "Rollout program returned no training rows across the entire batch"
        )
    start = sum(counts[: entries.rank])
    prompt_ids, rewards, raw, extra = table.split(
        [1, len(weights), len(weights), len(fields)], dim=1
    )
    batch = RewardBatch(
        rewards=rewards,
        weights=torch.tensor(weights, dtype=torch.float32),
        prompt_ids=prompt_ids[:, 0].long(),
        fields={name: extra[:, i] for i, name in enumerate(fields)},
        raw=raw,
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
    return Ranking(ranked, counts, batch, result)
