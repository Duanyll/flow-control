"""Generate fixed previews at committed step boundaries."""

from collections.abc import Sequence

from pydantic import PositiveInt

from flow_control.fc2.data import Reader
from flow_control.fc2.inference.batch import BatchGeneration
from flow_control.fc2.rewards import BaseScorer
from flow_control.fc2.runtime import current


class Validation(BatchGeneration):
    every: PositiveInt
    at_start: bool = False
    """Also validate the weights training starts or resumes from."""
    placement: str | None = None

    async def run(
        self,
        step: int,
        shared: Reader | None = None,
        *,
        start: bool = False,
        reward: Sequence[BaseScorer] = (),
    ) -> None:
        """Every entry calls this with `start` before its first update and
        again after each committed one. `reward` holds the scorers the entry
        trains on, for a validation that scores what it draws."""
        if self.at_start if start else step % self.every == 0:
            async with current().placement(self.placement):
                await self.generate(self.output.path / f"step_{step:07d}", shared)
                if self.placement is None:
                    await current().world.entries.barrier()
