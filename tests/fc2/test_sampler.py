"""Regressions at the boundaries between grid, transition and prediction."""

import asyncio

import torch
from pydantic import TypeAdapter
from torch import Tensor

from flow_control.fc2.runtime import Row
from flow_control.fc2.samplers import Sampler, begin
from flow_control.fc2.samplers.predictions.cfg import CfgPrediction
from flow_control.fc2.samplers.predictions.model import ModelPrediction
from flow_control.fc2.samplers.predictions.momentum import MomentumPrediction
from flow_control.fc2.samplers.predictions.tiled import TiledPrediction
from flow_control.fc2.samplers.trajectories.grid import GridSampler


def test_current_condition_and_branch_history() -> None:
    # FC1 derived/follow at 9414778 kept the other branch's first embedding.
    # A replacement row should update the point, without losing momentum.
    async def velocity(row: Row, *, variant: str = "default") -> Tensor:
        if variant == "uncond":
            return torch.zeros_like(row["prompt_embeds"])
        return row["prompt_embeds"] * row.get("sigma", 1.0)

    async def check() -> None:
        row = Row(
            prompt_embeds=torch.tensor(1.0),
            negative={"prompt_embeds": torch.tensor(3.0)},
            image_size=(16, 16),
            noisy_latents=torch.zeros(1, 1, 1),
        )
        other = row | {"prompt_embeds": torch.tensor(2.0)}
        predict = CfgPrediction(scale=2, negative_condition="positive").start(velocity)
        assert await predict(row) == 1
        assert await predict(other) == 2
        cfg = CfgPrediction(scale=2, prediction=MomentumPrediction(alpha=1, beta=0.5))
        a, b = cfg.start(velocity), cfg.start(velocity)
        assert await a(row) == -1
        assert await a(other) == 3
        assert await b(other) == 1

        # Ideogram 4 uses different weights on the same row, with no negative prompt.
        guided = CfgPrediction(
            scale=2,
            negative_condition="positive",
            negative=ModelPrediction(variant="uncond"),
        )
        assert "negative" not in guided.extra_inputs
        assert await guided.start(velocity)(other.without("negative")) == 4

        # Tiles take the replacement row's conditions too. Momentum runs once
        # per tile, so each tile extrapolates from its own previous velocity.
        def tiles(*values: float) -> list[dict[str, Tensor]]:
            return [{"prompt_embeds": torch.full((1, 1, 1), v)} for v in values]

        tiled = Row(
            noisy_latents=torch.zeros(1, 2, 1),
            image_size=(1, 2),
            tiling={"tile_size": 1, "overlap": 0, "stride": 1},
            tiles=tiles(1, 2),
        )
        momentum = MomentumPrediction(alpha=1, beta=0.5)
        predict = TiledPrediction(prediction=momentum).start(velocity)
        assert (await predict(tiled)).flatten().tolist() == [1, 2]
        moved = await predict(tiled | {"tiles": tiles(3, 4)})
        assert moved.flatten().tolist() == [5, 6]

        codec = TypeAdapter(Sampler)
        grid = codec.validate_python(
            {
                "type": "grid",
                "steps": 2,
                "shift": 3.0,
                "transition": {"type": "euler", "prediction": 2.0},
            }
        )
        rebuilt = codec.validate_json(codec.dump_json(grid))
        assert isinstance(rebuilt, GridSampler)
        assert "negative" in rebuilt.extra_inputs
        # The shift moves the midpoint to 3/4. CFG yields velocity -sigma.
        state = await rebuilt.start(velocity)(begin(row))
        assert state["noisy_latents"].item() == 0.25 + 0.75**2
        assert state["sigma"] == 0 and state["sigmas"] == (1.0, 0.75, 0.0)
        assert row["noisy_latents"].item() == 0 and "sigma" not in row

    asyncio.run(check())
