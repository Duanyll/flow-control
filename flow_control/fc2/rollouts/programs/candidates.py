"""Shared candidate generation, decoding and scoring."""

import asyncio
from abc import abstractmethod
from collections.abc import Callable

from pydantic import PositiveInt

from flow_control.fc2.processors import BaseProcessor
from flow_control.fc2.rewards import Scorers
from flow_control.fc2.runtime import Row

from ..base import BaseRolloutProgram, SampleOne, rollout_seed


class CandidateRolloutProgram(BaseRolloutProgram):
    candidates: PositiveInt = 2
    reward: Scorers | None

    @property
    def weights(self) -> tuple[float, ...]:
        return tuple(
            weight for scorer in self.reward or () for weight in scorer.weights
        )

    async def run(
        self,
        prompt: Row,
        *,
        seed: int,
        sample_one: SampleOne,
        processor: BaseProcessor,
        sampled: Callable[[], None],
    ) -> list[Row]:
        async with asyncio.TaskGroup() as tasks:
            draws = [
                tasks.create_task(
                    sample_one(
                        prompt,
                        seed=rollout_seed(seed, "candidate", i),
                        sampler=self.sampler,
                    )
                )
                for i in range(self.candidates)
            ]
            result = tasks.create_task(self.evaluate(draws, processor, seed))
            await asyncio.gather(*draws)
            sampled()
        return result.result()

    @abstractmethod
    async def evaluate(
        self, draws: list[asyncio.Task[Row]], processor: BaseProcessor, seed: int
    ) -> list[Row]:
        """Each candidate becomes available independently."""

    async def score(self, row: Row) -> tuple[float, ...]:
        if not self.reward:
            return ()
        async with asyncio.TaskGroup() as tasks:
            scores = [tasks.create_task(scorer.score(row)) for scorer in self.reward]
        columns = []
        for scorer, job in zip(self.reward, scores, strict=True):
            value = job.result()
            values = value if isinstance(value, tuple) else (value,)
            if len(values) != len(scorer.weights):
                raise ValueError(
                    f"{type(scorer).__name__} returned {len(values)} scores for {len(scorer.weights)} weights"
                )
            columns.extend(values)
        return tuple(columns)


async def decoded(row: Row, processor: BaseProcessor) -> Row:
    image = await processor.decode_output(row["clean_latents"], row)
    return row | {"clean_image": image}
