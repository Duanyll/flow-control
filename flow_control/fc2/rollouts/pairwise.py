"""Pair selection and preference aggregation within one prompt."""

import asyncio
import random
from itertools import combinations

from flow_control.fc2.rewards import BaseJudge, recorded
from flow_control.fc2.runtime import Row


def schedule(count: int, opponents: int | None, seed: int) -> list[tuple[int, int]]:
    """The games among `count` members. `opponents` None or at least
    `count - 1`: every pair `(i, j)`, `i < j`. Otherwise (even) a cycle seeded
    by `seed` connects each member with its `opponents / 2` nearest neighbors
    on either side, so every member meets `opponents` others and every pair
    plays once."""
    if opponents is None or opponents >= count - 1:
        return list(combinations(range(count), 2))
    order = list(range(count))
    random.Random(seed).shuffle(order)
    return [
        (left, order[(i + distance) % count])
        for i, left in enumerate(order)
        for distance in range(1, opponents // 2 + 1)
    ]


async def preference(
    judge: BaseJudge, a: Row, b: Row, swap_orders: bool = True
) -> float:
    """P(a over b). `swap_orders` asks both orders and folds them as
    `(p(a, b) + 1 - p(b, a)) / 2`, which cancels a position bias. Each order
    is one recorded request."""
    if not swap_orders:
        return await recorded(judge.judge(a, b))
    async with asyncio.TaskGroup() as tasks:
        ab = tasks.create_task(recorded(judge.judge(a, b)))
        ba = tasks.create_task(recorded(judge.judge(b, a)))
    return (ab.result() + 1 - ba.result()) / 2


async def win_rates(
    judge: BaseJudge,
    images: list[asyncio.Task[Row]],
    games: list[tuple[int, int]],
    swap_orders: bool,
) -> list[float]:
    """`(0.5 + wins) / (played + 1)` of each member over `games`: a tie with
    itself counts as half a game, so over every pair this is the mean of the
    win matrix with a 0.5 diagonal. A game starts as soon as both members
    are prepared."""

    async def prepare(image: asyncio.Task[Row]) -> Row:
        return await judge.prepare(await image)

    async def play(i: int, j: int) -> float:
        return await preference(judge, await members[i], await members[j], swap_orders)

    async with asyncio.TaskGroup() as tasks:
        members = [tasks.create_task(prepare(image)) for image in images]
        results = [tasks.create_task(play(i, j)) for i, j in games]
    wins = [0.5] * len(images)
    played = [1] * len(images)
    for (i, j), task in zip(games, results, strict=True):
        wins[i] += task.result()
        wins[j] += 1 - task.result()
        played[i] += 1
        played[j] += 1
    return [w / n for w, n in zip(wins, played, strict=True)]


if __name__ == "__main__":
    from typing import Literal

    from rich import print

    from flow_control.fc2.rewards import reward_requests

    class _Biased(BaseJudge):
        """`0.5 + (q_a - q_b) / 2` on the rows' quality, plus `bias` for the first."""

        type: Literal["_biased"] = "_biased"
        bias: float = 0.1

        async def judge(self, a: Row, b: Row) -> float:
            return 0.5 + (a["quality"] - b["quality"]) / 2 + self.bias

    class _Count:
        def __init__(self) -> None:
            self.done: list[bool] = []

        def on_submit(self) -> int:
            self.done.append(False)
            return len(self.done) - 1

        def on_done(self, index: int) -> None:
            self.done[index] = True

    # schedule: `opponents` distinct opponents per member, every pair once.
    for opponents in (2, 4):
        games = schedule(6, opponents, 0)
        met = [{j for g in games for j in g if i in g} - {i} for i in range(6)]
        assert len({frozenset(g) for g in games}) == len(games) == 3 * opponents
        assert all(len(m) == opponents for m in met), games
        assert games == schedule(6, opponents, 0)
        assert any(games != schedule(6, opponents, s) for s in (1, 2, 3))
    for opponents in (None, 5, 6):
        assert schedule(6, opponents, 0) == list(combinations(range(6), 2))

    async def main() -> None:
        judge = _Biased()
        lo, hi = Row(quality=0.2), Row(quality=0.8)
        count = _Count()
        reward_requests.set(count)
        # Both orders fold the position bias out; one order keeps it.
        assert abs(await preference(judge, lo, hi) - 0.2) < 1e-9
        assert abs(await preference(judge, lo, hi, swap_orders=False) - 0.3) < 1e-9
        assert count.done == [True] * 3, count.done

        # Every pair: the mean of the win matrix with a 0.5 diagonal, so a
        # rate is 0.5 + (K q_i - sum q) / 2K with the bias folded out.
        quality = [0.2, 0.8, 0.5, 0.9]
        images = [
            asyncio.create_task(asyncio.sleep(0, Row(quality=q))) for q in quality
        ]
        rates = await win_rates(judge, images, schedule(4, None, 0), True)
        expected = [0.5 + (4 * q - sum(quality)) / 8 for q in quality]
        assert all(abs(r - e) < 1e-9 for r, e in zip(rates, expected, strict=True)), (
            rates
        )
        assert len(count.done) == 3 + 2 * 6 and all(count.done)

    asyncio.run(main())
    print("[green]pairwise: schedule, folded preferences, win rates, requests[/green]")
