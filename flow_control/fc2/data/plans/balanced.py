"""Cost groups in a fresh random order every epoch, for a random cache."""

from itertools import batched
from typing import Literal

import torch
from pydantic import PositiveInt

from ..readers import Reader
from .base import BasePlan, generator, plan_registry


@plan_registry.register("balanced")
class BalancedPlan(BasePlan):
    """Groups of `group_size` rows of similar cost, back to back.

    The rows are permuted and cut into megabatches of `group_size *
    megabatch_groups`. Each megabatch is sorted by `(cost, sig)` and cut into
    groups, and the groups of all megabatches are shuffled. Sorting only
    inside random megabatches keeps every epoch's order random and each group
    tight in cost. Only the last megabatch can end in a short group; it goes
    last.
    """

    type: Literal["balanced"] = "balanced"
    group_size: PositiveInt = 16
    megabatch_groups: PositiveInt = 64

    def order(self, reader: Reader, *, seed: int, epoch: int) -> list[int]:
        entries = self.entries(reader)
        stream = generator(seed, epoch)
        rows = torch.randperm(len(entries), generator=stream).tolist()
        groups = [
            group
            for megabatch in batched(rows, self.group_size * self.megabatch_groups)
            for group in batched(
                sorted(megabatch, key=lambda i: entries[i].order), self.group_size
            )
        ]
        shuffled = torch.randperm(len(groups), generator=stream).tolist()
        ordered = sorted(
            (groups[i] for i in shuffled), key=lambda g: len(g) < self.group_size
        )
        return [i for group in ordered for i in group]


if __name__ == "__main__":
    from rich import print

    from flow_control.fc2.runtime import Row

    from ..cache.index import IndexEntry

    g = torch.Generator().manual_seed(0)
    costs = torch.randint(1, 6, (21,), generator=g).tolist()
    index = [IndexEntry(f"r{i}", c, "", None, str(i)) for i, c in enumerate(costs)]

    async def get(i: int) -> Row:
        raise AssertionError("a plan never reads a row")

    reader = Reader(len(index), get, index)
    plan = BalancedPlan(group_size=4, megabatch_groups=2)
    order = plan.order(reader, seed=1, epoch=0)
    print(order)
    assert sorted(order) == list(range(21))
    assert order == plan.order(reader, seed=1, epoch=0)
    assert order != plan.order(reader, seed=1, epoch=1)
    # Five full groups of non-decreasing cost, then the one short group.
    groups = [order[start : start + 4] for start in range(0, 21, 4)]
    assert [len(group) for group in groups] == [4, 4, 4, 4, 4, 1]
    for group in groups:
        assert [costs[i] for i in group] == sorted(costs[i] for i in group)
    print("[green]balanced: every row once, groups sorted by cost, short last[/green]")
