"""Shared candidate generation, decoding and scoring."""

import asyncio
from abc import abstractmethod
from collections.abc import Callable

from pydantic import PositiveInt

from flow_control.fc2.processors import BaseProcessor
from flow_control.fc2.rewards import (
    BaseScorer,
    Scorers,
    component_labels,
    component_weights,
    score_all,
)
from flow_control.fc2.runtime import Row, span

from ..base import BaseRolloutProgram, SampleOne, rollout_seed


class CandidateRolloutProgram(BaseRolloutProgram):
    candidates: PositiveInt = 2
    reward: Scorers = ()
    """Scorers of every candidate on its own."""

    @property
    def scorers(self) -> tuple[BaseScorer, ...]:
        return self.reward

    @property
    def labels(self) -> tuple[str, ...]:
        return component_labels(self.scorers)

    @property
    def weights(self) -> tuple[float, ...]:
        return component_weights(self.scorers)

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

    async def score(self, row: Row) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Raw and normalized components of the scorers for one decoded candidate."""
        return await score_all(self.scorers, row)


async def decoded(row: Row, processor: BaseProcessor) -> Row:
    with span("decode"):
        return row | await processor.decode_output(row["clean_latents"], row)
