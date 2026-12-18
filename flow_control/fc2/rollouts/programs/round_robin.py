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
    def weights(self) -> tuple[float, ...]:
        return (self.weight, *super().weights)

    async def finish(self, group: list[Row], *, processor: BaseProcessor) -> list[Row]:
        seed = rollout_seed(group[0]["sample_seed"], "pairwise")
        games = schedule(len(group), self.opponents, seed)
        async with asyncio.TaskGroup() as tasks:
            images = [tasks.create_task(decoded(row, processor)) for row in group]
        views = [job.result() for job in images]
        async with asyncio.TaskGroup() as tasks:
            wins = tasks.create_task(
                win_rates(self.judge, views, games, self.swap_orders)
            )
            scores = [tasks.create_task(self.score(view)) for view in views]
        return [
            row | {"reward": (rate, *score.result())}
            for row, rate, score in zip(group, wins.result(), scores, strict=True)
        ]
