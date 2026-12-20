"""Exchange only the small columns needed to rank a variable number of rows."""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from flow_control.fc2.rollouts import Advantages, BaseRolloutProgram, RewardBatch
from flow_control.fc2.runtime import Row, current


@dataclass(frozen=True)
class Ranking:
    rows: list[Row]
    """Every row this entry returned, each with `advantage` and `loss_weight`.
    A row with `loss_weight` 0 keeps its place in the training order and in the
    denominators, and is never forwarded."""
    counts: list[int]
    """Rows per entry. The rows of entry `r` follow those of the entries before
    it in every per-row field below."""
    batch: RewardBatch
    """Every row the programs returned, in entry order."""
    advantages: Advantages
    """One value per row of `batch`."""
    keys: list[str]
    """The `key` of every row of `batch`."""
    policy_versions: list[int]
    """The `policy_version` of every row of `batch`."""
    payloads: list[Any]
    """What each entry passed as `payload`, in entry order."""

    @property
    def loss_weights(self) -> Tensor:
        """One loss weight per row of `batch`: 1 where the estimator set none."""
        weights = self.advantages.loss_weights
        return torch.ones(len(self.keys)) if weights is None else weights


async def rank_rows(
    program: BaseRolloutProgram, rows: list[Row], payload: Any = None
) -> Ranking:
    """Rank the rows every entry's prompt programs returned. Every entry calls.

    `payload` is a host value of this entry that the others read beside the
    batch, such as its reward profile. It travels in the same exchange.
    """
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
    parts = await entries.gather(
        "rewards",
        {
            "table": torch.tensor(columns, dtype=torch.float32).reshape(-1, width),
            "keys": [row["key"] for row in rows],
            "policy_versions": [row["policy_version"] for row in rows],
            "payload": payload,
        },
    )
    counts = [len(part["table"]) for part in parts]
    table = torch.cat([part["table"] for part in parts])
    if not len(table):
        raise ValueError(
            "Rollout program returned no training rows across the entire batch"
        )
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
    # A zero-weight row stays: it holds its place in the training order and
    # counts in its update's denominator. The plan skips its forward, since
    # even a zero multiplier can propagate a non-finite gradient.
    loss_weights = result.loss_weights
    ranked = [
        row
        | {
            "advantage": float(result.values[i]),
            "loss_weight": 1.0 if loss_weights is None else float(loss_weights[i]),
        }
        for i, row in enumerate(rows, sum(counts[: entries.rank]))
    ]
    return Ranking(
        rows=ranked,
        counts=counts,
        batch=batch,
        advantages=result,
        keys=[key for part in parts for key in part["keys"]],
        policy_versions=[v for part in parts for v in part["policy_versions"]],
        payloads=[part["payload"] for part in parts],
    )


if __name__ == "__main__":
    from types import SimpleNamespace
    from typing import Literal, cast

    from rich import print

    from flow_control.fc2.runtime import Entry, Runtime

    def advantages(batch: RewardBatch) -> Advantages:
        # Flagged rows are not trained on. The first row counts half.
        weights = 1 - batch.fields["flag"]
        weights[0] = 0.5
        return Advantages(batch.combined - batch.combined.mean(), weights)

    program = cast(
        BaseRolloutProgram,
        SimpleNamespace(
            advantage_fields=("flag",), weights=(0.75, 0.25), advantages=advantages
        ),
    )
    rows = [
        Row(
            key=f"k{i}",
            prompt_id=i // 2,
            policy_version=3,
            reward=(float(i), 1.0),
            reward_raw=(10.0 * i, 2.0),
            flag=float(i % 3 == 1),
        )
        for i in range(5)
    ]

    class _Check(Entry):
        type: Literal["ranking-check"] = "ranking-check"

        async def main(self) -> None:
            ranking = await rank_rows(program, rows, {"waited": 1.5})
            # Rows 1 and 4 have weight 0. They stay, with every count and column.
            assert ranking.counts == [5] and len(ranking.rows) == 5
            assert ranking.loss_weights.tolist() == [0.5, 0.0, 1.0, 1.0, 0.0]
            assert [r["loss_weight"] for r in ranking.rows] == [0.5, 0.0, 1.0, 1.0, 0.0]
            combined = [0.25 + 0.75 * i for i in range(5)]
            assert ranking.batch.combined.tolist() == combined
            assert [r["advantage"] for r in ranking.rows] == [
                c - 1.75 for c in combined
            ]
            assert ranking.batch.raw is not None
            assert ranking.batch.raw[:, 0].tolist() == [0.0, 10.0, 20.0, 30.0, 40.0]
            assert ranking.batch.prompt_ids.tolist() == [0, 0, 1, 1, 2]
            assert ranking.keys == ["k0", "k1", "k2", "k3", "k4"]
            assert ranking.policy_versions == [3] * 5
            assert ranking.payloads == [{"waited": 1.5}]

            # Without loss weights from the estimator every row counts fully.
            plain = SimpleNamespace(
                advantage_fields=(),
                weights=(0.75, 0.25),
                advantages=lambda batch: Advantages(batch.combined),
            )
            ranking = await rank_rows(cast(BaseRolloutProgram, plain), rows)
            assert ranking.loss_weights.tolist() == [1.0] * 5
            assert all(r["loss_weight"] == 1.0 for r in ranking.rows)
            assert ranking.payloads == [None]

    Runtime(device="cpu", entry=_Check()).run()
    print("[green]zero-weight rows stay ranked; keys, versions and payloads ok[/green]")
