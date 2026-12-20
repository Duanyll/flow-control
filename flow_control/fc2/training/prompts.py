"""Which source rows one prompt batch reads.

The indices of batch `step` are a pure function of the plan, the source's
planning metadata, the seed and `step`, so every entry derives the same ones
and a resume needs nothing but the committed step.
"""

import asyncio
from collections.abc import Callable
from functools import cache
from typing import Literal

import torch

from flow_control.fc2.data import BasePlan, Reader
from flow_control.fc2.data.plans.auto import AutoPlan
from flow_control.fc2.data.plans.balanced import BalancedPlan
from flow_control.fc2.data.plans.packed import PackedPlan
from flow_control.fc2.rollouts import rollout_seed
from flow_control.utils.logging import get_logger

logger = get_logger(__name__)

PromptSampling = Literal["chunked", "independent"]
"""`chunked` reads consecutive rows of the plan's order, one pass after another:
no prompt repeats within a pass, and the prompts of a batch are adjacent in
cost. `independent` draws a fresh random subset for every batch, blind to cost
(baseline reproduction)."""


def check_prompts(
    sampling: PromptSampling, plan: BasePlan, reader: Reader, count: int, ranks: int
) -> None:
    """Reject a batch the source cannot fill and warn when chunked batches
    split cost groups across entries. The entry calls it before any model work.

    With `chunked`, entry `r` of `ranks` takes prompts `r, r + ranks, ...` of a
    batch, so a block of `ranks` prompts lies in one cost group of the plan
    while the walk has consumed whole groups. A short group at the end of a
    pass, or a duplicate a batch skips at a pass boundary, shifts every later
    block, after which one block per group straddles two groups of possibly
    different cost. That costs throughput, never correctness.
    """
    size = len(reader)
    if count > size:
        raise ValueError(
            f"Cannot take {count} distinct prompts per batch from a source of "
            f"{size} rows; lower prompts or use a larger dataset."
        )
    if sampling == "independent":
        if reader.index is not None and all(
            isinstance(entry.loc, tuple) for entry in reader.index
        ):
            raise ValueError(
                "prompt_sampling 'independent' is not supported on a packed cache "
                "(random seeks across shards); use 'chunked' or a random cache."
            )
        return
    grouped = plan.select(reader) if isinstance(plan, AutoPlan) else plan
    if not isinstance(grouped, BalancedPlan | PackedPlan):
        return
    short = size % grouped.group_size
    if short % ranks:
        logger.warning(
            f"{size} rows leave a plan group of {short} rows (group_size "
            f"{grouped.group_size}), not a multiple of the {ranks} entries: once a "
            "pass walks past it, one block of prompts per group straddles two cost "
            "groups. Set data.limit to a multiple of group_size to keep every "
            "entry on one group."
        )


async def prompt_indices(
    sampling: PromptSampling,
    plan: BasePlan,
    reader: Reader,
    count: int,
    step: int,
    seed: int,
) -> list[int]:
    """Source indices of prompt batch `step`, distinct and the same on every
    entry. `check_prompts` has accepted `count`."""
    if sampling == "independent":
        # FC1's derive_seed(seed, f"prompts:{step}"), so that independent
        # batches reproduce FC1 baselines.
        stream = torch.Generator().manual_seed(
            rollout_seed(seed, "prompts", step) % 2**63
        )
        return torch.randperm(len(reader), generator=stream)[:count].tolist()
    return await asyncio.to_thread(_chunked, plan, reader, count, step, seed)


def _chunked(
    plan: BasePlan, reader: Reader, count: int, step: int, seed: int
) -> list[int]:
    """Replay the walk from batch 0. Batches inside a pass only move the
    position; one that crosses into the next pass reads both orders."""
    size = len(reader)
    order = cache(lambda epoch: plan.order(reader, seed=seed, epoch=epoch))
    epoch, position, left = 0, 0, step
    while left:
        inside = min(left, (size - position) // count)
        position += inside * count
        left -= inside
        if position == size:
            epoch, position = epoch + 1, 0
        elif left:
            _, epoch, position = _take(order, size, count, epoch, position)
            left -= 1
    return _take(order, size, count, epoch, position)[0]


def _take(
    order: Callable[[int], list[int]], size: int, count: int, epoch: int, position: int
) -> tuple[list[int], int, int]:
    """One batch from `position` of pass `epoch`, and the pass and position
    after it. A batch that crosses into the next pass skips the rows it already
    holds; a skipped row is consumed, so that pass does not visit it."""
    end = position + count
    taken = order(epoch)[position:end]
    if end < size:
        return taken, epoch, end
    if end == size:
        return taken, epoch + 1, 0
    seen, rest, consumed = set(taken), order(epoch + 1), 0
    while len(taken) < count:
        index = rest[consumed]
        consumed += 1
        if index not in seen:
            taken.append(index)
    if consumed == size:
        return taken, epoch + 2, 0
    return taken, epoch + 1, consumed


if __name__ == "__main__":
    import logging

    from rich import print

    from flow_control.fc2.data.cache.index import IndexEntry
    from flow_control.fc2.data.plans.plain import PlainPlan
    from flow_control.fc2.runtime import Row

    async def get(index: int) -> Row:
        raise AssertionError("prompt selection never reads a row")

    def cached(size: int) -> Reader:
        costs = torch.randint(1, 6, (size,), generator=torch.Generator().manual_seed(3))
        index = [
            IndexEntry(f"r{i}", int(c), "", None, str(i)) for i, c in enumerate(costs)
        ]
        return Reader(size, get, index)

    async def batches(
        sampling: PromptSampling, plan: BasePlan, reader: Reader, count: int, n: int
    ) -> list[list[int]]:
        return [
            await prompt_indices(sampling, plan, reader, count, step, seed=7)
            for step in range(n)
        ]

    async def check() -> None:
        reader, plan = cached(23), BalancedPlan(group_size=4, megabatch_groups=2)
        orders = [plan.order(reader, seed=7, epoch=e) for e in range(3)]
        for count in (4, 8, 23):
            walk = await batches("chunked", plan, reader, count, 2 * 23 // count + 1)
            assert all(len(set(batch)) == count for batch in walk)
            assert [i for batch in walk for i in batch][:23] == orders[0]
        # 23 rows in batches of 8: batch 2 holds the last 7 rows of pass 0 and
        # the first row of pass 1 it does not already hold. Rows it skips are
        # consumed, so batch 3 goes on right after that row.
        walk = await batches("chunked", plan, reader, 8, 4)
        tail = orders[0][16:]
        first = next(k for k, i in enumerate(orders[1]) if i not in tail)
        assert walk[2] == tail + [orders[1][first]]
        assert walk[3] == orders[1][first + 1 : first + 9]
        # A batch of the whole source is one pass.
        assert await batches("chunked", plan, reader, 23, 3) == orders
        # Without an index the plan is a seeded permutation per pass.
        raw = Reader(5, get)
        assert await batches("chunked", AutoPlan(), raw, 5, 2) == [
            PlainPlan().order(raw, seed=7, epoch=e) for e in range(2)
        ]
        # Independent draws read only the source size and change with the step.
        draws = await batches("independent", plan, reader, 8, 3)
        assert all(len(set(d)) == 8 for d in draws) and draws[0] != draws[1]
        assert draws == await batches("independent", AutoPlan(), Reader(23, get), 8, 3)

    asyncio.run(check())

    records: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    logger.addHandler(handler)
    auto = AutoPlan(group_size=4)
    check_prompts("chunked", auto, cached(24), 8, 2)  # whole groups only
    check_prompts("chunked", auto, cached(23), 8, 1)  # one entry cannot straddle
    check_prompts("chunked", AutoPlan(), Reader(23, get), 8, 2)  # no cost groups
    assert not records, records
    check_prompts("chunked", auto, cached(23), 8, 2)
    assert len(records) == 1 and "group of 3 rows" in records[0], records
    packed = [IndexEntry(f"r{i}", 1, "", None, (0, i, 1)) for i in range(4)]
    for sampling, reader, count in (
        ("chunked", cached(4), 5),
        ("independent", Reader(4, get, packed), 2),
    ):
        try:
            check_prompts(sampling, auto, reader, count, 1)
        except ValueError as error:
            print("rejected:", error)
        else:
            raise AssertionError((sampling, count))
    print("[green]chunked walks whole passes, independent draws, checks hold[/green]")
