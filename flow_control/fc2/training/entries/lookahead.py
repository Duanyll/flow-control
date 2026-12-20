"""Sample the next prompt batch before updating on the current one."""

from collections.abc import AsyncIterator
from typing import Literal

from flow_control.fc2.runtime import Row, current, entry_registry

from .rollouts import BaseRollouts, Launch


@entry_registry.register("lookahead")
class LookaheadRollouts(BaseRollouts):
    """Fixed placement. Work after sampled() may overlap the optimizer update."""

    type: Literal["lookahead"] = "lookahead"

    async def batches(self, start: int, launch: Launch) -> AsyncIterator[list[Row]]:
        pending = None
        for step in range(start, self.steps):
            # All updates to the shared policy must finish before sampling.
            await current().world.entries.barrier()
            version = start if pending is None else step - 1
            groups = await launch(step, version)
            if pending is not None:
                # The reward gather in update also ensures that all entries
                # have finished reading the policy for the next batch.
                yield await self.finish(pending)
            pending = groups
        if pending is not None:
            yield await self.finish(pending)
