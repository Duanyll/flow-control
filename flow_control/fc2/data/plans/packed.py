"""Whole shards in a fresh random order every epoch, for a packed cache."""

from itertools import batched, groupby
from typing import Literal

import torch
from pydantic import PositiveInt

from flow_control.utils.logging import get_logger, warn_once

from ..readers import Reader
from .base import BasePlan, generator, plan_registry

logger = get_logger(__name__)


@plan_registry.register("packed")
class PackedPlan(BasePlan):
    """Shards permuted, each read from start to end.

    `pack` stores each shard as a random megabatch sorted by `(cost, sig)`,
    so consecutive `group_size` rows of a shard form a group and no group
    spans two shards. A shard shorter than the others, the last one `pack`
    wrote, goes last. A shard whose length `group_size` does not divide ends
    in a short group, which shifts the batch boundaries after it: pack with a
    `shard_size` that `group_size` divides.
    """

    type: Literal["packed"] = "packed"
    group_size: PositiveInt = 16
    shuffle_within_shard: bool = False
    """Also permute the groups of each shard, keeping a short one last: more
    seeks inside a shard, still one shard at a time."""

    def order(self, reader: Reader, *, seed: int, epoch: int) -> list[int]:
        entries = self.entries(reader)
        shard_of = []
        for i, entry in enumerate(entries):
            if not isinstance(entry.loc, tuple):
                raise TypeError(
                    "Plan packed needs a packed cache, whose rows are located by "
                    f"(shard, offset, size); row {i} has loc {entry.loc!r}. Use the "
                    "balanced plan on a random cache."
                )
            shard_of.append(entry.loc[0])
        shards = [
            list(run) for _, run in groupby(range(len(entries)), shard_of.__getitem__)
        ]
        full = max(map(len, shards), default=0)
        if len(shards) > 1 and full % self.group_size:
            warn_once(
                logger,
                f"Packed shards of {full} rows are not a multiple of group_size="
                f"{self.group_size}; every shard ends in a short group, which "
                "shifts the batch boundaries after it.",
            )
        stream = generator(seed, epoch)
        picked = []
        for shard in torch.randperm(len(shards), generator=stream).tolist():
            rows = shards[shard]
            if self.shuffle_within_shard:
                groups = list(batched(rows, self.group_size))
                inner = torch.randperm(len(groups), generator=stream).tolist()
                ordered = sorted(
                    (groups[j] for j in inner), key=lambda g: len(g) < self.group_size
                )
                rows = [i for group in ordered for i in group]
            picked.append(rows)
        picked.sort(key=lambda rows: len(rows) < full)
        return [i for rows in picked for i in rows]


if __name__ == "__main__":
    from rich import print

    from flow_control.fc2.runtime import Row

    from ..cache.index import IndexEntry

    # Three shards of 8, 8 and 5 rows.
    index = [IndexEntry(f"r{i}", 1, "", None, (i // 8, 0, 0)) for i in range(21)]

    async def get(i: int) -> Row:
        raise AssertionError("a plan never reads a row")

    reader = Reader(len(index), get, index)
    whole, inner = (PackedPlan(group_size=4, shuffle_within_shard=s) for s in (0, 1))
    orders = [
        (whole.order(reader, seed=1, epoch=e), inner.order(reader, seed=1, epoch=e))
        for e in range(4)
    ]
    print(orders[0])
    for pair in orders:
        for order in pair:
            # Full shards whole in either order, then the short shard with its
            # short group last; every group is a run of one shard.
            assert sorted(order[:16]) == list(range(16))
            assert order[16:] == [16, 17, 18, 19, 20]
            groups = [order[s : s + 4] for s in range(0, 21, 4)]
            assert all(g == list(range(g[0], g[0] + len(g))) for g in groups)
            assert all(g[0] // 8 == g[-1] // 8 for g in groups)
        # The inner shuffle keeps the shard order.
        assert [pair[0][s] // 8 for s in (0, 8)] == [pair[1][s] // 8 for s in (0, 8)]
    assert len({tuple(pair[0]) for pair in orders}) > 1
    assert any(pair[0] != pair[1] for pair in orders)
    assert orders[0] == (
        whole.order(reader, seed=1, epoch=0),
        inner.order(reader, seed=1, epoch=0),
    )
    # Shards of 6 rows end in a short group of 2 when group_size is 4.
    unaligned = [IndexEntry(f"r{i}", 1, "", None, (i // 6, 0, 0)) for i in range(12)]
    assert PackedPlan(group_size=4).order(Reader(12, get, unaligned), seed=0, epoch=0)
    try:
        PackedPlan().order(
            Reader(1, get, [IndexEntry("a", 1, "", None, "a")]), seed=0, epoch=0
        )
    except TypeError as error:
        print("rejected:", error)
    else:
        raise AssertionError("a random cache index is not packed")
    print("[green]packed: shards whole and contiguous, the short one last[/green]")
