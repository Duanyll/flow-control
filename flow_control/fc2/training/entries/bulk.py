"""Sample a whole prompt batch inside its placement, then update."""

from collections.abc import AsyncIterator
from typing import Literal

from flow_control.fc2.runtime import Row, current, entry_registry

from .rollouts import BaseRollouts, Launch


@entry_registry.register("bulk")
class BulkRollouts(BaseRollouts):
    type: Literal["bulk"] = "bulk"
    placement: str | None = None

    async def batches(self, start: int, launch: Launch) -> AsyncIterator[list[Row]]:
        for step in range(start, self.steps):
            async with current().placement(self.placement):
                if self.placement is None:
                    await current().world.entries.barrier()
                rows = await self.finish(await launch(step, step))
            yield rows
            del rows
