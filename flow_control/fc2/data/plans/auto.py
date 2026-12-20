"""Choose the plan from what the source records about its rows."""

from typing import Literal

from pydantic import PositiveInt

from ..readers import Reader
from .balanced import BalancedPlan
from .base import BasePlan, plan_registry
from .packed import PackedPlan
from .plain import PlainPlan
from .sorted import SortedPlan


@plan_registry.register("auto")
class AutoPlan(BasePlan):
    """The plan a consumer gets without naming one.

    A raw source has no index and gets `plain`. On a cache, `shuffle=False`
    gets `sorted`; otherwise a packed cache gets `packed` and a random cache
    `balanced`. Those two put `group_size` rows of similar cost side by side,
    whole groups back to back. An entry cuts the order into batches and gives
    rank `r` of `R` the rows `r, r + R, ...` of each batch. When the batch is a
    multiple of `group_size`, every batch holds whole groups, so at any moment
    the ranks take adjacent rows of one cost-sorted group, and a forward of
    `micro_batch` rows stays inside one group when `micro_batch * R` divides
    `group_size`.
    """

    type: Literal["auto"] = "auto"
    shuffle: bool = True
    """False visits the rows in a fixed order, for validation and inference."""
    group_size: PositiveInt = 16
    """Adjacent rows of similar cost, for plans that sort by cost."""
    megabatch_groups: PositiveInt = 64
    """Groups sorted together on a random cache."""
    shuffle_mode: Literal["auto", "strict", "shard"] = "auto"
    """On a packed cache, `strict` permutes rows across shards at the price of
    random seeks. `auto` and `shard` read one shard after another; `shard`
    rejects a cache that is not packed."""

    def select(self, reader: Reader) -> BasePlan:
        if reader.index is None:
            return PlainPlan(shuffle=self.shuffle)
        if not self.shuffle:
            return SortedPlan()
        packed = all(isinstance(entry.loc, tuple) for entry in reader.index)
        if packed and self.shuffle_mode != "strict":
            return PackedPlan(group_size=self.group_size)
        if self.shuffle_mode == "shard":
            raise ValueError(
                "shuffle_mode 'shard' needs a packed cache (the pack entry); this "
                "cache has rows outside shards. Use 'auto' or 'strict'."
            )
        return BalancedPlan(
            group_size=self.group_size, megabatch_groups=self.megabatch_groups
        )

    def order(self, reader: Reader, *, seed: int, epoch: int) -> list[int]:
        return self.select(reader).order(reader, seed=seed, epoch=epoch)


if __name__ == "__main__":
    from rich import print

    from flow_control.fc2.runtime import Row

    from ..cache.index import IndexEntry

    async def get(i: int) -> Row:
        raise AssertionError("a plan never reads a row")

    def cache(*locs: str | tuple[int, int, int]) -> Reader:
        index = [IndexEntry(str(i), 3 - i, "", None, loc) for i, loc in enumerate(locs)]
        return Reader(len(index), get, index)

    raw = Reader(3, get)
    scattered, packed = cache("0", "1", "2"), cache(*[(0, 0, 0)] * 3)
    mixed = cache("0", (0, 0, 0), "2")
    cases = [
        (AutoPlan(), raw, PlainPlan()),
        (AutoPlan(shuffle=False), raw, PlainPlan(shuffle=False)),
        (AutoPlan(shuffle=False, shuffle_mode="shard"), packed, SortedPlan()),
        (AutoPlan(group_size=2), packed, PackedPlan(group_size=2)),
        (AutoPlan(shuffle_mode="strict"), packed, BalancedPlan()),
        (AutoPlan(megabatch_groups=3), scattered, BalancedPlan(megabatch_groups=3)),
        (AutoPlan(), mixed, BalancedPlan()),
    ]
    for auto, source, expected in cases:
        assert auto.select(source) == expected, (auto, auto.select(source))
        assert sorted(auto.order(source, seed=0, epoch=0)) == [0, 1, 2]
    assert AutoPlan(shuffle=False).order(scattered, seed=0, epoch=0) == [2, 1, 0]
    for source in (scattered, mixed):
        try:
            AutoPlan(shuffle_mode="shard").select(source)
        except ValueError as error:
            print("rejected:", error)
        else:
            raise AssertionError("shard mode without shards")
    print("[green]auto: plain, sorted, packed or balanced by the index[/green]")
