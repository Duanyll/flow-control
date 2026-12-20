"""Pairwise win rate and optional pointwise rewards for each candidate."""

import asyncio
from typing import Annotated, Literal

from pydantic import Field

from flow_control.fc2.processors import BaseProcessor
from flow_control.fc2.rewards import Judge, Scorers
from flow_control.fc2.runtime import Row

from ..base import rollout_registry, rollout_seed
from ..pairwise import schedule, win_rates
from .candidates import CandidateRolloutProgram, decoded


@rollout_registry.register("round_robin")
class RoundRobinRolloutProgram(CandidateRolloutProgram):
    type: Literal["round_robin"] = "round_robin"
    candidates: Annotated[int, Field(ge=2)] = 2
    judge: Judge
    reward: Scorers | None = None
    swap_orders: bool = True
    opponents: Annotated[int, Field(ge=2, multiple_of=2)] | None = None
    weight: float = 1.0

    @property
    def labels(self) -> tuple[str, ...]:
        return ("round_robin", *super().labels)

    @property
    def weights(self) -> tuple[float, ...]:
        return (self.weight, *super().weights)

    async def evaluate(
        self, draws: list[asyncio.Task[Row]], processor: BaseProcessor, seed: int
    ) -> list[Row]:
        async def view(draw: asyncio.Task[Row]) -> Row:
            return await decoded(await draw, processor)

        async def score_one(
            image: asyncio.Task[Row],
        ) -> tuple[tuple[float, ...], tuple[float, ...]]:
            return await self.score(await image)

        games = schedule(len(draws), self.opponents, rollout_seed(seed, "pairwise"))
        async with asyncio.TaskGroup() as tasks:
            images = [tasks.create_task(view(draw)) for draw in draws]
            scores = [tasks.create_task(score_one(image)) for image in images]
            wins = tasks.create_task(
                win_rates(self.judge, images, games, self.swap_orders)
            )
        return [
            draw.result()
            | {
                "reward": (rate, *score.result()[1]),
                "reward_raw": (rate, *score.result()[0]),
            }
            for draw, rate, score in zip(draws, wins.result(), scores, strict=True)
        ]
