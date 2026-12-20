"""A shifted sigma grid, and the sampler that takes one transition per interval."""

import math
from collections.abc import Callable
from itertools import pairwise
from typing import Literal

from pydantic import PositiveInt
from torch import Tensor

from flow_control.fc2.runtime import Row

from ..base import (
    Advance,
    BaseSampler,
    Predict,
    Transition,
    Velocity,
    sampler_registry,
)
from ..shift import ConstantShift, Shift
from ..transitions.euler import EulerTransition


class BaseGrid(BaseSampler):
    """`steps` model evaluations from the row's sigma to `sigma_end` along a
    shifted grid. A subclass chooses how it moves across each interval."""

    steps: PositiveInt = 20
    sigma_end: float = 0.0
    shift: Shift = ConstantShift()
    custom_sigmas: tuple[float, ...] | None = None
    """Explicit grid of `steps + 1` sigmas from the row's sigma to `sigma_end`.
    Replaces `shift`."""

    @property
    def extra_inputs(self) -> set[str]:
        return super().extra_inputs | {"model_image_size"}

    def sigmas(self, row: Row) -> list[float]:
        """The `steps + 1` noise levels this grid visits from the row's sigma.
        The first one is where the grid starts, even where it relabels the
        row's sigma."""
        start, end = row["sigma"], self.sigma_end
        if self.custom_sigmas is None:
            return self.shift.sigmas(row, self.steps, start, end)
        first, last = self.custom_sigmas[0], self.custom_sigmas[-1]
        if (
            len(self.custom_sigmas) != self.steps + 1
            or not math.isclose(first, start, abs_tol=1e-2)
            or not math.isclose(last, end, abs_tol=1e-6)
        ):
            raise ValueError(
                f"custom_sigmas must hold steps + 1 = {self.steps + 1} entries from "
                f"the row's sigma {start} to sigma_end {end}; got "
                f"{len(self.custom_sigmas)} entries {first} -> {last}."
            )
        # Official grids label the pure noise just below 1 (HiDream 0.999).
        return list(self.custom_sigmas)

    def finish(self, row: Row, x: Tensor, sigmas: list[float]) -> Row:
        """The state after this grid. Its sigmas continue those of an earlier
        grid of the same call, which ended where this one began."""
        executed = (*row.get("sigmas", ())[:-1], *sigmas)
        return row | {"noisy_latents": x, "sigma": sigmas[-1], "sigmas": executed}

    async def walk(self, row: Row, step: Callable[[int], Predict]) -> Row:
        """Take `step(index)` across each interval of the grid."""
        sigmas = self.sigmas(row)
        x = row["noisy_latents"]
        for index, (sigma, end) in enumerate(pairwise(sigmas)):
            x = await step(index)(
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


@sampler_registry.register("grid")
class GridSampler(BaseGrid):
    type: Literal["grid"] = "grid"
    transition: Transition = EulerTransition()

    def start(self, velocity: Velocity) -> Advance:
        step = self.transition.start(velocity)

        async def advance(row: Row) -> Row:
            return await self.walk(row, lambda index: step)

        return advance


if __name__ == "__main__":
    import asyncio

    import torch
    from pydantic import TypeAdapter
    from rich import print

    from flow_control.fc2.samplers import Sampler, begin

    async def velocity(row: Row, /, *, variant: str = "default") -> Tensor:
        return row["noisy_latents"] * row["sigma"]

    codec = TypeAdapter(Sampler)
    row = Row(noisy_latents=torch.ones(1, 2, 2), image_size=(16, 32))

    # A grid split at a point of the whole grid takes the same steps.
    whole = codec.validate_python({"type": "grid", "steps": 6, "shift": 3.0})
    assert isinstance(whole, GridSampler)
    reference = asyncio.run(whole.start(velocity)(begin(row)))
    middle = reference["sigmas"][4]
    head = whole.model_copy(update={"steps": 4, "sigma_end": middle})
    tail = whole.model_copy(update={"steps": 2})
    state = asyncio.run(head.start(velocity)(begin(row)))
    state = asyncio.run(tail.start(velocity)(state))
    torch.testing.assert_close(state["sigmas"], reference["sigmas"])
    torch.testing.assert_close(state["noisy_latents"], reference["noisy_latents"])

    # An explicit grid relabels the row's sigma 1 as its first entry.
    custom = (0.999, 0.6, 0.2, 0.0)
    explicit = whole.model_copy(update={"steps": 3, "custom_sigmas": custom})
    state = asyncio.run(explicit.start(velocity)(begin(row)))
    assert state["sigmas"] == custom and state["sigma"] == 0.0
    try:
        asyncio.run(explicit.start(velocity)(begin(row | {"sigma": 0.5})))
    except ValueError as error:
        assert "custom_sigmas must hold steps + 1 = 4" in str(error)
    else:
        raise AssertionError("an explicit grid must start near the row's sigma")
    print("[green]grid: partial grids on the whole grid, explicit sigmas[/green]")
