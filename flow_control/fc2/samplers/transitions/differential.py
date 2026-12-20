"""Differential diffusion: a per-token edit strength decides when each token
leaves the noised source and follows the model."""

from typing import Literal

import torch
from einops import repeat
from pydantic import ConfigDict, Field
from torch import Tensor

from flow_control.fc2.runtime import Row
from flow_control.utils.condition_image import ConditionImage, ConditionImageSpec

from ..base import BaseTransition, Predict, Transition, Velocity, transition_registry
from .euler import EulerTransition


@transition_registry.register("differential_diffusion")
class DifferentialDiffusionTransition(BaseTransition):
    """Tokens whose strength in `inpaint_mask_latents` is below the grid's
    progress are put back on the source noised to the step's sigma, then
    `transition` takes the step. The initial noise is the latents of the first
    step, so the grid has to start at sigma 1."""

    model_config = ConfigDict(
        validate_by_name=True, validate_by_alias=True, serialize_by_alias=True
    )

    type: Literal["differential_diffusion"] = "differential_diffusion"
    source: ConditionImageSpec = Field("inpaint", alias="from")
    transition: Transition = EulerTransition()

    @property
    def extra_inputs(self) -> set[str]:
        source = ConditionImage.parse(self.source).latents_field
        return super().extra_inputs | {"inpaint_mask_latents", source}

    def start(self, velocity: Velocity) -> Predict:
        step = self.transition.start(velocity)
        source = ConditionImage.parse(self.source)
        noise: Tensor | None = None

        async def differential(point: Row) -> Tensor:
            nonlocal noise
            x = point["noisy_latents"]
            if noise is None:
                noise = x
            mask = point["inpaint_mask_latents"]
            strength = repeat(
                mask, "b n p -> b n (c p)", c=x.shape[2] // mask.shape[2]
            ).to(x)
            sigma = x.new_tensor(point["sigma"])
            reference = (1.0 - sigma) * source.latents(point).to(x) + sigma * noise
            keep = (1.0 - strength) > point["step_index"] / point["step_count"]
            return await step(
                point | {"noisy_latents": torch.where(keep, reference, x)}
            )

        return differential


if __name__ == "__main__":
    import asyncio

    from pydantic import TypeAdapter
    from rich import print

    from flow_control.fc2.samplers import Sampler, begin
    from flow_control.fc2.samplers.trajectories.grid import GridSampler

    async def velocity(row: Row, /, *, variant: str = "default") -> Tensor:
        return torch.ones_like(row["noisy_latents"])

    # Four tokens of strength 0, 0.25, 0.5 and 1 on the grid 1, 0.75, 0.5,
    # 0.25, 0. A token sits on the noised source while 1 - strength exceeds
    # the progress step_index / 4, so the last sigma it is put back at is
    # 0.25, 0.5, 0.75 and never. A velocity of 1 moves it by that sigma to
    # the end: (1 - s) source + s (noise - 1), with noise 2 the start.
    source = torch.arange(8.0).reshape(1, 4, 2)
    row = Row(
        noisy_latents=torch.full((1, 4, 2), 2.0),
        image_size=(16, 16),
        inpaint_mask_latents=torch.tensor([0.0, 0.25, 0.5, 1.0]).reshape(1, 4, 1),
        reference_latents=(torch.zeros(1, 4, 2), source),
    )
    codec = TypeAdapter(Sampler)
    sampler = codec.validate_python(
        {
            "type": "grid",
            "steps": 4,
            "transition": {"type": "differential_diffusion", "from": "reference[1]"},
        }
    )
    assert isinstance(sampler, GridSampler)
    assert sampler.extra_inputs == {
        "inpaint_mask_latents",
        "reference_latents",
        "model_image_size",
        "tiling",
    }
    # Configs cross ranks as JSON dumps, under the alias FC1 configs use.
    dumped = sampler.model_dump(mode="json")
    assert dumped["transition"]["from"] == "reference[1]"
    assert codec.validate_python(dumped) == sampler
    state = asyncio.run(sampler.start(velocity)(begin(row)))
    assert state["sigmas"] == (1.0, 0.75, 0.5, 0.25, 0.0), state["sigmas"]
    s = torch.tensor([0.25, 0.5, 0.75, 1.0]).reshape(1, 4, 1)
    torch.testing.assert_close(state["noisy_latents"], (1 - s) * source + s)
    print("[green]differential_diffusion: release schedule over the grid ok[/green]")
