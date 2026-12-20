"""One program owns one prompt's experiment, including auxiliary samples."""

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Annotated, Protocol

from pydantic import SerializeAsAny

from flow_control.fc2.processors import BaseProcessor
from flow_control.fc2.rewards import BaseScorer
from flow_control.fc2.runtime import Config, Row
from flow_control.fc2.samplers import Sampler
from flow_control.fc2.samplers.trajectories.grid import GridSampler
from flow_control.utils.registry import Registry, RegistryUnion

from .advantage import AdvantageEstimator, Advantages, PerPromptAdvantage, RewardBatch


def rollout_seed(seed: int, *parts: object) -> int:
    """Stable per-prompt and per-member randomness independent of task order."""
    identity = ":".join(map(str, (seed, *parts))).encode()
    return int.from_bytes(hashlib.sha256(identity).digest()[:8], "little")


class SampleOne(Protocol):
    async def __call__(
        self, row: Row, *, seed: int, sampler: Sampler, variant: str | None = None
    ) -> Row:
        """Initialize noise and collect the endpoint or a replayable trajectory."""
        ...


class BaseRolloutProgram(Config, ABC):
    sampler: Sampler = GridSampler()
    advantage: AdvantageEstimator = PerPromptAdvantage()

    @property
    def labels(self) -> tuple[str, ...]:
        """One name per reward component in the returned rows."""
        return ("reward",)

    @property
    def weights(self) -> tuple[float, ...]:
        """One weight per reward component in the returned rows."""
        return (1.0,)

    @property
    def scorers(self) -> tuple[BaseScorer, ...]:
        """The scorers this program applies to each policy sample on its own.
        Validation scores its previews with them unless told otherwise."""
        return ()

    @abstractmethod
    async def run(
        self,
        prompt: Row,
        *,
        seed: int,
        sample_one: SampleOne,
        processor: BaseProcessor,
        sampled: Callable[[], None],
    ) -> list[Row]:
        """Return training rows with rewards. Optionally call sampled() as soon
        as subsequent work may overlap an update to the sampling policy.

        `reward` holds one value per label, in the range the advantage reads.
        `reward_raw`, when a row has it, holds the same components as their
        scorers returned them.
        """

    @property
    def advantage_fields(self) -> tuple[str, ...]:
        """Numeric scalar row fields `advantages` reads from `batch.fields`.
        They travel with the rewards as float32 columns."""
        return self.advantage.fields

    def advantages(self, batch: RewardBatch) -> Advantages:
        return self.advantage(batch)


rollout_registry = Registry("fc2.rollout", base=BaseRolloutProgram)
RolloutProgram = SerializeAsAny[
    Annotated[BaseRolloutProgram, RegistryUnion(rollout_registry, "type")]
]
