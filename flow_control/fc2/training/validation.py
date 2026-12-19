"""Generate fixed previews at committed step boundaries."""

from pydantic import PositiveInt

from flow_control.fc2.data import Reader
from flow_control.fc2.inference import ImageGeneration
from flow_control.fc2.runtime import current


class Validation(ImageGeneration):
    every: PositiveInt
    placement: str | None = None

    async def run(self, step: int, shared: Reader | None = None) -> None:
        if step % self.every == 0:
            async with current().placement(self.placement):
                # A preview can immediately route to a newly woken worker.
                await current().barrier()
                await self.generate(self.output / f"step_{step:07d}", shared)
                if self.placement is None:
                    await current().world.entries.barrier()
