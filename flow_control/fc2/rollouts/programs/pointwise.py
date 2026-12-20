"""Independent samples and one or more scalar rewards per image."""

import asyncio
from typing import Literal, Self

from pydantic import model_validator

from flow_control.fc2.processors import BaseProcessor
from flow_control.fc2.rewards import Scorers
from flow_control.fc2.runtime import Row

from ..base import rollout_registry
from .candidates import CandidateRolloutProgram, decoded


@rollout_registry.register("pointwise")
class PointwiseRolloutProgram(CandidateRolloutProgram):
    type: Literal["pointwise"] = "pointwise"
    reward: Scorers

    @model_validator(mode="after")
    def _has_scorers(self) -> Self:
        if not self.reward:
            raise ValueError("`pointwise` needs at least one scorer in `reward`.")
        return self

    async def evaluate(
        self, draws: list[asyncio.Task[Row]], processor: BaseProcessor, seed: int
    ) -> list[Row]:
        async def evaluate_one(draw: asyncio.Task[Row]) -> Row:
            row = await draw
            raw, scores = await self.score(await decoded(row, processor))
            return row | {"reward": scores, "reward_raw": raw}

        async with asyncio.TaskGroup() as tasks:
            jobs = [tasks.create_task(evaluate_one(draw)) for draw in draws]
        return [job.result() for job in jobs]
