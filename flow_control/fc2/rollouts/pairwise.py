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
    judge: BaseJudge, rows: list[Row], games: list[tuple[int, int]], swap_orders: bool
) -> list[float]:
    async with asyncio.TaskGroup() as tasks:
        prepared = [tasks.create_task(judge.prepare(row)) for row in rows]
    members = [job.result() for job in prepared]
    async with asyncio.TaskGroup() as tasks:
        results = [
            tasks.create_task(preference(judge, members[i], members[j], swap_orders))
            for i, j in games
        ]
    wins = [0.0] * len(rows)
    played = [0] * len(rows)
    for (i, j), task in zip(games, results, strict=True):
        wins[i] += task.result()
        wins[j] += 1 - task.result()
        played[i] += 1
        played[j] += 1
    return [w / n for w, n in zip(wins, played, strict=True)]
