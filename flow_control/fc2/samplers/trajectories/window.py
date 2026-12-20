"""Flow-GRPO's SDE window: a grid that draws noise in a few random steps."""

from typing import Literal, Self

import torch
from pydantic import model_validator

from flow_control.fc2.runtime import Row

from ..base import Advance, Velocity, sampler_registry
from ..transitions.base import GaussianTransition
from .grid import GridSampler


@sampler_registry.register("sde_window_grid")
class SdeWindowGridSampler(GridSampler):
    """`size` consecutive steps take the transition with `eta` instead of its
    own. The window lies inside `window_range`, by default every step but the
    last, and its start is drawn from the call's generator before the first
    step, so it differs per row."""

    type: Literal["sde_window_grid"] = "sde_window_grid"
    size: int
    window_range: tuple[int, int] | None = None
    eta: float

    @model_validator(mode="after")
    def _transition_has_eta(self) -> Self:
        if not isinstance(self.transition, GaussianTransition):
            raise ValueError(
                "sde_window_grid needs a transition with `eta`; "
                f"{type(self.transition).__name__} has none."
            )
        return self

    @property
    def extra_inputs(self) -> set[str]:
        return super().extra_inputs | {"sampling_seed"}

    def window(self, generator: torch.Generator) -> tuple[int, int]:
        """The first and one past the last step of a window drawn from `generator`."""
        start, end = self.window_range or (0, self.steps - 1)
        if not 0 <= start < end < self.steps or not 0 < self.size <= end - start:
            raise ValueError(
                f"SDE window size={self.size} does not fit range=({start}, {end}) "
                f"of {self.steps} steps."
            )
        first = int(
            torch.randint(
                start,
                end - self.size + 1,
                (),
                generator=generator,
                device=generator.device,
            )
        )
        return first, first + self.size

    def start(self, velocity: Velocity) -> Advance:
        transition = self.transition
        assert isinstance(transition, GaussianTransition)  # checked at validation
        predict = transition.prediction.start(velocity)
        ode = transition.bind(predict)
        sde = transition.model_copy(update={"eta": self.eta}).bind(predict)

        async def advance(row: Row) -> Row:
            generator = row.get("generator")
            if generator is None:
                raise ValueError(
                    "sde_window_grid draws its window from the call's generator: "
                    "give the row it starts from a sampling_seed"
                )
            first, last = self.window(generator)
            return await self.walk(
                row, lambda index: sde if first <= index < last else ode
            )

        return advance


if __name__ == "__main__":
    import asyncio

    from pydantic import TypeAdapter
    from rich import print
    from torch import Tensor

    from flow_control.fc2.samplers import Replay, Sampler, begin
    from flow_control.fc2.samplers.predictions.momentum import MomentumPrediction
    from flow_control.fc2.samplers.transitions.differential import (
        DifferentialDiffusionTransition,
    )
    from flow_control.fc2.samplers.transitions.euler import EulerTransition

    async def velocity(row: Row, /, *, variant: str = "default") -> Tensor:
        return torch.tanh(row["noisy_latents"]) + row["sigma"]

    codec = TypeAdapter(Sampler)
    settings = {"type": "sde_window_grid", "steps": 8, "size": 3, "eta": 0.7}
    sampler = codec.validate_python(settings)
    assert isinstance(sampler, SdeWindowGridSampler)
    assert codec.validate_json(codec.dump_json(sampler)) == sampler
    assert sampler.extra_inputs == {"sampling_seed", "model_image_size", "tiling"}
    row = Row(noisy_latents=torch.randn(1, 4, 2), image_size=(16, 32))

    # Each row's window starts where a draw from its generator says; the steps
    # inside it are the only stochastic ones, recorded with the window's eta.
    for seed in range(4):
        first, last = sampler.window(torch.Generator().manual_seed(seed))
        replay = Replay()
        seeded = begin(row | {"sampling_seed": seed, "replay": replay})
        asyncio.run(sampler.start(velocity)(seeded))
        assert [s["step_index"] for s in replay.steps] == list(range(first, last))
        assert all(s["transition"].eta == 0.7 for s in replay.steps)

    # Both transitions share one prediction, so momentum carries across the
    # window: with eta 0 inside it, the window grid is the plain grid.
    momentum = EulerTransition(prediction=MomentumPrediction(alpha=0.5, beta=0.5))
    plain = GridSampler(steps=8, transition=momentum)
    windowed = SdeWindowGridSampler(steps=8, size=3, eta=0.0, transition=momentum)
    seeded = begin(row | {"sampling_seed": 0})
    torch.testing.assert_close(
        asyncio.run(windowed.start(velocity)(seeded))["noisy_latents"],
        asyncio.run(plain.start(velocity)(seeded))["noisy_latents"],
        rtol=0,
        atol=0,
    )
    for bad, error in (
        ({"transition": DifferentialDiffusionTransition()}, "needs a transition with `eta`"),
        ({"size": 8}, "does not fit"),
    ):  # fmt: skip
        try:
            asyncio.run(codec.validate_python(settings | bad).start(velocity)(seeded))
        except ValueError as e:
            assert error in str(e), e
        else:
            raise AssertionError(bad)
    print(
        "[green]sde_window_grid: seeded window, recorded steps, shared history[/green]"
    )
