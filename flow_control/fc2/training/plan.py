"""Cut a ranked prompt batch into optimizer updates that every entry agrees on."""

import math
from bisect import bisect_left
from collections.abc import AsyncIterator, Mapping
from typing import Any

import torch
from torch import Tensor

from flow_control.fc2.rollouts import rollout_seed
from flow_control.fc2.runtime import Row, current
from flow_control.utils.logging import get_logger, warn_once

from .dynamics.base import BaseRolloutDynamics
from .ranking import Ranking
from .update import Microbatch, Update

logger = get_logger(__name__)


def pass_order(prompt_ids: Tensor, seed: int, step: int, index: int) -> Tensor:
    """Indices into `Ranking.batch` in the order pass `index` of prompt batch
    `step` trains its candidates.

    The seeded permutation applies to the candidates in prompt order, which is
    the entry order of a single entry. The order therefore does not depend on
    how many entries share the batch.
    """
    prompt_order = torch.argsort(prompt_ids, stable=True)
    generator = torch.Generator().manual_seed(rollout_seed(seed, step, "order", index))
    return prompt_order[torch.randperm(len(prompt_order), generator=generator)]


def cut(
    owners: Tensor, trained: Tensor, size: int, entries: int
) -> list[tuple[int, int, list[int]]]:
    """Consecutive updates of `size` training rows, the last one shorter.

    `owners` holds the entry of every training row of a pass and `trained`
    whether it is forwarded, both in training order. Returns the first and end
    position of each update and the rows each entry forwards in it.
    """
    updates = []
    for start in range(0, len(owners), size):
        stop = min(start + size, len(owners))
        forwarded = owners[start:stop][trained[start:stop]]
        counts = torch.bincount(forwarded, minlength=entries).tolist()
        updates.append((start, stop, counts))
    return updates


async def _microbatches(
    rows: list[Row], rounds: int, micro_batch: int, padding_from: int | None
) -> AsyncIterator[Microbatch]:
    for start in range(0, rounds * micro_batch, micro_batch):
        padding = padding_from is not None and start >= padding_from
        yield Microbatch(rows[start : start + micro_batch], padding=padding)


async def rollout_update(
    dynamics: BaseRolloutDynamics,
    ranking: Ranking,
    *,
    seed: int,
    step: int,
    train_batch_size: int,
    num_inner_epochs: int,
    micro_batch: int,
    state: Mapping[str, Any],
) -> AsyncIterator[Update]:
    """The optimizer updates of prompt batch `step`, in order. Every entry
    iterates all of them and runs each with `dynamics.update`.

    Pass `p` orders the candidates with `pass_order` and expands candidate `k`
    with a generator seeded by `rollout_seed(seed, step, k, "expand", p)`. A
    candidate's training rows stay together. An update is the next
    `train_batch_size` rows of the pass, on whichever entries own them, and the
    last update of a pass holds what is left. Its loss is the mean of
    `loss_weight * loss` over its rows on all entries, where every row carries
    its candidate's full `loss_weight`. Rows of a zero-weight candidate count
    in that mean and are not forwarded.
    """
    entries = current().world.entries
    # Every candidate expands, also one that is never forwarded: its rows hold
    # their place in the order.
    passes = [
        [
            dynamics.expand(
                row,
                torch.Generator().manual_seed(
                    rollout_seed(seed, step, row["key"], "expand", index)
                ),
            )
            for row in ranking.rows
        ]
        for index in range(num_inner_epochs)
    ]
    # All an entry cannot derive is how many rows the candidates of the others
    # expand to. With that, every entry knows the size of each update and how
    # many rows each entry forwards in it, so all run the same rounds.
    lengths = await entries.gather(
        "training_rows", [[len(items) for items in expanded] for expanded in passes]
    )
    owners = torch.arange(entries.size).repeat_interleave(torch.tensor(ranking.counts))
    trained = ranking.loss_weights != 0
    first = sum(ranking.counts[: entries.rank])
    group = dynamics.dit.get().shard_group
    shard = group.size() if group is not None else 1
    leader = entries.rank // shard * shard

    for index, expanded in enumerate(passes):
        order = pass_order(ranking.batch.prompt_ids, seed, step, index)
        count = torch.tensor([n for part in lengths for n in part[index]])[order]
        starts = (count.cumsum(0) - count).tolist()
        total = int(count.sum())
        if not total:
            raise ValueError(
                f"{type(dynamics).__name__}.expand returned no training rows "
                "for the entire prompt batch"
            )
        if total % train_batch_size and entries.rank == 0:
            warn_once(
                logger,
                f"A pass over a prompt batch has {total} training rows, which "
                f"train_batch_size ({train_batch_size}) does not divide. "
                "The tail update uses a smaller effective batch.",
            )
        # The rows this entry forwards and their positions in the pass.
        positions: list[int] = []
        rows: list[Row] = []
        mine = (owners[order] == entries.rank).nonzero().flatten().tolist()
        for place in mine:
            local = int(order[place]) - first
            weight = ranking.rows[local]["loss_weight"]
            if weight:
                items = expanded[local]
                positions.extend(range(starts[place], starts[place] + len(items)))
                rows.extend(item | {"loss_weight": weight} for item in items)
        updates = cut(
            owners[order].repeat_interleave(count),
            trained[order].repeat_interleave(count),
            train_batch_size,
            entries.size,
        )
        for number, (start, stop, forwards) in enumerate(updates):
            chunk = rows[bisect_left(positions, start) : bisect_left(positions, stop)]
            rounds = max(1, math.ceil(max(forwards) / micro_batch))
            # A replica without rows in a round still owes one graph. Its
            # leader supplies it and the other shards join passively.
            replica = max(forwards[leader : leader + shard])
            padding_from = replica if entries.rank == leader else None
            yield Update(
                _microbatches(chunk, rounds, micro_batch, padding_from),
                seed,
                step,
                # Gradient reduction averages over the entries.
                entries.size / (stop - start),
                rounds,
                state,
                batch_rows=total,
                train_batch_size=train_batch_size,
                last=index == num_inner_epochs - 1 and number == len(updates) - 1,
            )


if __name__ == "__main__":
    from types import SimpleNamespace
    from typing import Literal, cast

    from rich import print

    from flow_control.fc2.rollouts import Advantages, RewardBatch
    from flow_control.fc2.runtime import Entry, Runtime

    # The same seeded order whether one entry holds prompts 0, 1, 2 or two
    # entries hold 0, 2 and 1: compare by (prompt, member).
    one = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])
    two = torch.tensor([0, 0, 0, 2, 2, 2, 1, 1, 1])
    member = torch.tensor([0, 1, 2] * 3)
    for index in range(3):
        a, b = pass_order(one, 5, 7, index), pass_order(two, 5, 7, index)
        assert sorted(a.tolist()) == list(range(9))
        assert torch.equal(one[a], two[b]) and torch.equal(member[a], member[b])
    assert not torch.equal(pass_order(one, 5, 7, 0), pass_order(one, 5, 7, 1))
    assert not torch.equal(pass_order(one, 5, 7, 0), pass_order(one, 5, 8, 0))

    # Eleven rows over two entries in updates of four: the tail holds three,
    # and an entry's count leaves out the rows nobody forwards.
    owners = torch.tensor([0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0])
    trained = torch.tensor([1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.bool)
    assert cut(owners, trained, 4, 2) == [
        (0, 4, [2, 0]),
        (4, 8, [1, 2]),
        (8, 11, [3, 0]),
    ]

    keys = ["a", "b", "c", "d", "e"]
    sizes = {"a": 2, "b": 3, "c": 1, "d": 2, "e": 3}
    weights = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.5])
    prompt_ids = torch.tensor([0, 0, 1, 2, 2])

    def expand(row: Row, generator: torch.Generator) -> list[Row]:
        draws = torch.rand(sizes[row["key"]], generator=generator).tolist()
        return [row | {"item": i, "draw": draw} for i, draw in enumerate(draws)]

    stub = SimpleNamespace(
        expand=expand,
        dit=SimpleNamespace(get=lambda: SimpleNamespace(shard_group=None)),
    )

    def ranking(loss_weights: Tensor) -> Ranking:
        return Ranking(
            rows=[
                Row(key=key, loss_weight=weight)
                for key, weight in zip(keys, loss_weights.tolist(), strict=True)
            ],
            counts=[5],
            batch=RewardBatch(torch.zeros(5, 1), torch.ones(1), prompt_ids, {}),
            advantages=Advantages(torch.zeros(5), loss_weights),
            keys=keys,
            policy_versions=[0] * 5,
            payloads=[None],
        )

    async def collect(loss_weights: Tensor, **options: int) -> list[Update]:
        updates = rollout_update(
            cast(BaseRolloutDynamics, stub),
            ranking(loss_weights),
            seed=5,
            step=7,
            state={"price": 1.0},
            **options,
        )
        return [update async for update in updates]

    class _Check(Entry):
        type: Literal["plan-check"] = "plan-check"

        async def main(self) -> None:
            updates = await collect(
                weights, train_batch_size=4, num_inner_epochs=2, micro_batch=2
            )
            # Two passes of eleven rows: 4 + 4 + 3 each, only the very last is last.
            assert [u.loss_scale for u in updates] == [1 / 4, 1 / 4, 1 / 3] * 2
            assert [u.last for u in updates] == [False] * 5 + [True]
            assert all(u.batch_rows == 11 and u.train_batch_size == 4 for u in updates)
            assert all(u.epoch == 7 and u.state == {"price": 1.0} for u in updates)
            seen: list[list[tuple[str, int, float]]] = []
            for number, update in enumerate(updates):
                micros = [micro async for micro in update.rows]
                rows = [row for micro in micros for row in micro.rows]
                assert len(micros) == update.rounds == max(1, math.ceil(len(rows) / 2))
                assert all(len(micro.rows) <= 2 for micro in micros)
                # One padding graph only where the update forwards nothing.
                assert [m.padding for m in micros] == (
                    [True] if not rows else [False] * len(micros)
                )
                if number % 3 == 0:
                    seen.append([])
                seen[-1].extend((r["key"], r["item"], r["draw"]) for r in rows)
                assert all(
                    r["loss_weight"] == (0.5 if r["key"] == "e" else 1.0) for r in rows
                )
            for index, forwarded in enumerate(seen):
                # By hand: the permuted candidates, each with its own draws, in
                # row order, without the zero-weight candidate b.
                expected = []
                for candidate in pass_order(prompt_ids, 5, 7, index).tolist():
                    key = keys[candidate]
                    generator = torch.Generator().manual_seed(
                        rollout_seed(5, 7, key, "expand", index)
                    )
                    draws = torch.rand(sizes[key], generator=generator).tolist()
                    if key != "b":
                        expected += [(key, i, draw) for i, draw in enumerate(draws)]
                assert forwarded == expected, (forwarded, expected)
            assert seen[0] != seen[1]

            # Nothing forwarded at all: every update is one padding round.
            idle = await collect(
                torch.zeros(5), train_batch_size=8, num_inner_epochs=1, micro_batch=3
            )
            assert [u.loss_scale for u in idle] == [1 / 8, 1 / 3]
            for update in idle:
                micros = [micro async for micro in update.rows]
                assert update.rounds == 1 and len(micros) == 1
                assert micros[0].padding and not micros[0].rows

    Runtime(device="cpu", entry=_Check()).run()
    print("[green]pass order, update cuts, zero-weight rows and padding ok[/green]")
