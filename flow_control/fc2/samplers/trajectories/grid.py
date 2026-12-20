"""A shifted sigma grid, and the sampler that takes one transition per interval."""

from itertools import pairwise
from typing import Literal

from pydantic import PositiveInt
from torch import Tensor

from flow_control.fc2.runtime import Row

from ..base import Advance, BaseSampler, Transition, Velocity, sampler_registry
from ..shift import ConstantShift, Shift
from ..transitions.euler import EulerTransition


class BaseGrid(BaseSampler):
    """`steps` model evaluations along a shifted grid. A subclass chooses how
    it moves across each interval."""

    steps: PositiveInt = 20
    shift: Shift = ConstantShift()

    @property
    def extra_inputs(self) -> set[str]:
        return super().extra_inputs | {"model_image_size"}

    def sigmas(self, row: Row) -> list[float]:
        """The `steps + 1` noise levels this grid visits for the row."""
        return self.shift.sigmas(row, self.steps)

    def finish(self, row: Row, x: Tensor, sigmas: list[float]) -> Row:
        """The state after this grid. Its sigmas continue those of an earlier
        grid of the same call, which ended where this one began."""
        executed = (*row.get("sigmas", ())[:-1], *sigmas)
        return row | {"noisy_latents": x, "sigma": sigmas[-1], "sigmas": executed}


@sampler_registry.register("grid")
class GridSampler(BaseGrid):
    type: Literal["grid"] = "grid"
    transition: Transition = EulerTransition()

    def start(self, velocity: Velocity) -> Advance:
        step = self.transition.start(velocity)

        async def advance(row: Row) -> Row:
            sigmas = self.sigmas(row)
            x = row["noisy_latents"]
            for index, (sigma, end) in enumerate(pairwise(sigmas)):
                x = await step(
                    row
                    | {
                        "noisy_latents": x,
                        "sigma": sigma,
                        "sigma_next": end,
                        "step_index": index,
                        "step_count": self.steps,
                    }
                )
            return self.finish(row, x, sigmas)

        return advance
