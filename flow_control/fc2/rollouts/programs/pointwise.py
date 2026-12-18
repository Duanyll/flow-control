"""Independent samples and one or more scalar rewards per image."""

import asyncio
from typing import Literal

from flow_control.fc2.processors import BaseProcessor
from flow_control.fc2.rewards import Scorers
from flow_control.fc2.runtime import Row

from ..base import rollout_registry
from .candidates import CandidateRolloutProgram, decoded


@rollout_registry.register("pointwise")
class PointwiseRolloutProgram(CandidateRolloutProgram):
    type: Literal["pointwise"] = "pointwise"
    reward: Scorers

    async def finish(self, group: list[Row], *, processor: BaseProcessor) -> list[Row]:
        async def evaluate(row: Row) -> Row:
            scores = await self.score(await decoded(row, processor))
            return row | {"reward": scores}

        async with asyncio.TaskGroup() as tasks:
            jobs = [tasks.create_task(evaluate(row)) for row in group]
        return [job.result() for job in jobs]
