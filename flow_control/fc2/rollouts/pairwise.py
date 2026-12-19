"""Pair selection and preference aggregation within one prompt."""

import asyncio
import random
from itertools import combinations

from flow_control.fc2.rewards import BaseJudge
from flow_control.fc2.runtime import Row


def schedule(count: int, opponents: int | None, seed: int) -> list[tuple[int, int]]:
    """A seeded cycle connects each member with its nearest neighbors on either side."""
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
    if not swap_orders:
        return await judge.judge(a, b)
    async with asyncio.TaskGroup() as tasks:
        ab = tasks.create_task(judge.judge(a, b))
        ba = tasks.create_task(judge.judge(b, a))
    return (ab.result() + 1 - ba.result()) / 2


async def win_rates(
    judge: BaseJudge,
    images: list[asyncio.Task[Row]],
    games: list[tuple[int, int]],
    swap_orders: bool,
) -> list[float]:
    async def prepare(image: asyncio.Task[Row]) -> Row:
        return await judge.prepare(await image)

    async def play(i: int, j: int) -> float:
        return await preference(judge, await members[i], await members[j], swap_orders)

    async with asyncio.TaskGroup() as tasks:
        members = [tasks.create_task(prepare(image)) for image in images]
        results = [tasks.create_task(play(i, j)) for i, j in games]
    wins = [0.0] * len(images)
    played = [0] * len(images)
    for (i, j), task in zip(games, results, strict=True):
        wins[i] += task.result()
        wins[j] += 1 - task.result()
        played[i] += 1
        played[j] += 1
    return [w / n for w, n in zip(wins, played, strict=True)]
