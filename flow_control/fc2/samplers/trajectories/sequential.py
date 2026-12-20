"""Stages of one trajectory, and the stages that move a row without the model."""

import math
from typing import Literal

from pydantic import ConfigDict, Field

from flow_control.fc2.runtime import Row
from flow_control.utils.condition_image import ConditionImage, ConditionImageSpec

from ..base import Advance, BaseSampler, Sampler, Velocity, randn, sampler_registry


@sampler_registry.register("sequential")
class SequentialSampler(BaseSampler):
    """Each stage starts from the state the previous one returned. A bare list
    of samplers means this."""

    type: Literal["sequential"] = "sequential"
    steps: tuple[Sampler, ...]

    def start(self, velocity: Velocity) -> Advance:
        stages = [stage.start(velocity) for stage in self.steps]

        async def advance(row: Row) -> Row:
            for stage in stages:
                row = await stage(row)
            return row

        return advance


def renoise(row: Row, sigma_end: float) -> Row:
    """The forward process from the row's sigma up to `sigma_end`: the clean
    part scales by `c` and Gaussian noise tops the std up to `sigma_end`."""
    a, b = row["sigma"], sigma_end
    if b == a:
        return row
    c = (1 - b) / (1 - a)
    x = c * row["noisy_latents"] + math.sqrt(b**2 - (c * a) ** 2) * randn(row)
    return row | {"noisy_latents": x, "sigma": b}


@sampler_registry.register("renoise")
class RenoiseSampler(BaseSampler):
    """The forward process to `sigma_end` at or above the row's sigma. No
    model call."""

    type: Literal["renoise"] = "renoise"
    sigma_end: float

    @property
    def extra_inputs(self) -> set[str]:
        return super().extra_inputs | {"sampling_seed"}

    def start(self, velocity: Velocity) -> Advance:
        async def advance(row: Row) -> Row:
            return renoise(row, self.sigma_end)

        return advance


@sampler_registry.register("init_latent")
class InitLatentSampler(BaseSampler):
    """The latents of a condition image at sigma 0, renoised to `sigma_end`:
    the start of SDEdit. The default 1 keeps nothing of the image."""

    model_config = ConfigDict(
        validate_by_name=True, validate_by_alias=True, serialize_by_alias=True
    )

    type: Literal["init_latent"] = "init_latent"
    source: ConditionImageSpec = Field(alias="from")
    sigma_end: float = 1.0

    @property
    def extra_inputs(self) -> set[str]:
        source = ConditionImage.parse(self.source).latents_field
        return super().extra_inputs | {"sampling_seed", source}

    def start(self, velocity: Velocity) -> Advance:
        source = ConditionImage.parse(self.source)

        async def advance(row: Row) -> Row:
            latents = source.latents(row).float()
            if latents.shape != row["noisy_latents"].shape:
                raise ValueError(
                    f"init_latent source {self.source} has shape {tuple(latents.shape)}, "
                    f"the row's latents {tuple(row['noisy_latents'].shape)}."
                )
            return renoise(
                row | {"noisy_latents": latents, "sigma": 0.0}, self.sigma_end
            )

        return advance


if __name__ == "__main__":
    import asyncio

    import torch
    from pydantic import TypeAdapter
    from rich import print
    from torch import Tensor

    from flow_control.fc2.samplers import Sampler, begin
    from flow_control.fc2.samplers.trajectories.grid import GridSampler

    async def velocity(row: Row, /, *, variant: str = "default") -> Tensor:
        return torch.tanh(row["noisy_latents"]) + row["sigma"]

    codec = TypeAdapter(Sampler)
    source = torch.randn(1, 4, 2, generator=torch.Generator().manual_seed(1))
    row = Row(
        noisy_latents=torch.randn(1, 4, 2, generator=torch.Generator().manual_seed(2)),
        image_size=(16, 32),
        reference_latents=(torch.zeros(1, 1, 2), source),
        sampling_seed=3,
    )

    # SDEdit as a bare list: the grid's steps count from the renoised sigma.
    sdedit = codec.validate_python(
        [
            {"type": "init_latent", "from": "reference[1]", "sigma_end": 0.6},
            {"type": "grid", "steps": 3},
        ]
    )
    assert isinstance(sdedit, SequentialSampler)
    assert codec.validate_json(codec.dump_json(sdedit)) == sdedit
    assert sdedit.model_dump(mode="json")["steps"][0]["from"] == "reference[1]"
    assert sdedit.extra_inputs == {"sampling_seed", "reference_latents", "model_image_size", "tiling"}  # fmt: skip
    state = asyncio.run(sdedit.start(velocity)(begin(row)))
    torch.testing.assert_close(
        torch.tensor(state["sigmas"]), torch.tensor([0.6, 0.4, 0.2, 0.0])
    )
    noise = torch.randn(1, 4, 2, generator=torch.Generator().manual_seed(3))
    start = 0.4 * source + 0.6 * noise
    grid = GridSampler(steps=3)
    alone = asyncio.run(grid.start(velocity)(row | {"noisy_latents": start, "sigma": 0.6}))  # fmt: skip
    torch.testing.assert_close(state["noisy_latents"], alone["noisy_latents"])

    # Time travel: the second grid's sigmas continue the first's from the
    # renoised level; the level the first grid reached is dropped.
    travel = codec.validate_python(
        [
            {"type": "grid", "steps": 2, "sigma_end": 0.4},
            {"type": "renoise", "sigma_end": 0.7},
            {"type": "grid", "steps": 2},
        ]
    )
    state = asyncio.run(travel.start(velocity)(begin(row)))
    torch.testing.assert_close(
        torch.tensor(state["sigmas"]), torch.tensor([1.0, 0.7, 0.7, 0.35, 0.0])
    )
    # Inversion: from the clean latents up to 1 and back.
    inversion = codec.validate_python(
        [
            {"type": "init_latent", "from": "reference[1]", "sigma_end": 0.0},
            {"type": "grid", "steps": 2, "sigma_end": 1.0},
        ]
    )
    state = asyncio.run(inversion.start(velocity)(begin(row.without("sampling_seed"))))
    assert state["sigmas"] == (0.0, 0.5, 1.0) and state["sigma"] == 1.0
    try:
        asyncio.run(sdedit.start(velocity)(begin(row | {"reference_latents": (source, source[:, :2])})))  # fmt: skip
    except ValueError as error:
        assert "has shape (1, 2, 2)" in str(error)
    else:
        raise AssertionError("init_latent must reject a source of another shape")
    print("[green]sequential: SDEdit, time travel and inversion stages[/green]")
