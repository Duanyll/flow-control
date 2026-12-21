"""Predict the tiles of a large image one by one and feather them together."""

import asyncio
from typing import Literal

from einops import rearrange
from torch import Tensor

from flow_control.fc2.runtime import Row
from flow_control.utils.tiling import TileLayout, extract_tiles, stitch_tiles

from ..base import (
    STEP_KEYS,
    BasePrediction,
    Predict,
    Prediction,
    Velocity,
    prediction_registry,
)
from .model import ModelPrediction

WHOLE_IMAGE = ("tiling", "tiles", "model_image_size", "clean_latents")
"""Fields of a tiled row that describe the whole image, not one tile."""
POINT = (*STEP_KEYS, "generator", "trajectory", "guidance")
"""Fields a tile takes from the row at every call."""


@prediction_registry.register("tiled")
class TiledPrediction(BasePrediction):
    """On a row with `tiling`, predict each tile and feather-stitch the
    velocities. A tile is conditioned on its entry of the row's `tiles`, or on
    the row itself, at its own `image_size`. A row without `tiling` passes
    through."""

    type: Literal["tiled"] = "tiled"
    prediction: Prediction = ModelPrediction()

    @property
    def extra_inputs(self) -> set[str]:
        return super().extra_inputs | {"tiling", "tiles"}

    def start(self, velocity: Velocity) -> Predict:
        whole = self.prediction.start(velocity)
        # One child per tile, so that history such as momentum is per tile.
        children: list[Predict] = []

        async def predict(row: Row) -> Tensor:
            if "tiling" not in row:
                return await whole(row)
            layout = TileLayout.model_validate(row["tiling"])
            stride = layout.stride
            specs = layout.token_specs(row["image_size"])
            sources = row.get("tiles") or (row,) * len(specs)
            if len(sources) != len(specs):
                raise ValueError(
                    f"The row's tiling plans {len(specs)} tiles, its `tiles` holds "
                    f"{len(sources)} conditions."
                )
            if not children:
                children.extend(self.prediction.start(velocity) for _ in specs)
            height, width = (length // stride for length in row["image_size"])
            grid = rearrange(
                row["noisy_latents"], "b (h w) d -> b d h w", h=height, w=width
            )
            point = row.pick(*POINT)
            tiles = [
                source.without(*WHOLE_IMAGE, "guidance")
                | point
                | {
                    "image_size": (spec.height * stride, spec.width * stride),
                    "noisy_latents": rearrange(crop, "b d h w -> b (h w) d"),
                }
                for source, spec, crop in zip(
                    sources, specs, extract_tiles(grid, specs), strict=True
                )
            ]
            async with asyncio.TaskGroup() as group:
                jobs = [
                    group.create_task(child(tile))
                    for child, tile in zip(children, tiles, strict=True)
                ]
            velocities = [
                rearrange(job.result(), "b (h w) d -> b d h w", h=s.height, w=s.width)
                for job, s in zip(jobs, specs, strict=True)
            ]
            stitched = stitch_tiles(velocities, specs, height, width)
            return rearrange(stitched, "b d h w -> b (h w) d")

        return predict


if __name__ == "__main__":
    import torch
    from rich import print

    from flow_control.fc2.samplers.predictions.momentum import MomentumPrediction

    # A 6 x 6 token image in four 4 x 4 tiles overlapping by two tokens, each
    # tile conditioned on its index. The model returns 2 x + condition.
    calls: list[tuple[int, ...]] = []

    async def velocity(row: Row, /, *, variant: str = "default") -> Tensor:
        calls.append(tuple(row["image_size"]))
        assert row["guidance"] == 2.5
        return 2 * row["noisy_latents"] + row["prompt_embeds"]

    x = torch.linspace(-3, 3, 36).reshape(1, 36, 1)
    tiling = {"tile_size": 4, "overlap": 2, "stride": 1}
    shared = Row(
        noisy_latents=x,
        guidance=2.5,
        image_size=(6, 6),
        prompt_embeds=torch.tensor(7.0),
        tiling=tiling,
        sigma=0.5,
    )
    # Constant conditions stitch back exactly, four calls at the tile size.
    result = asyncio.run(TiledPrediction().start(velocity)(shared))
    torch.testing.assert_close(result, 2 * x + 7)
    assert calls == [(4, 4)] * 4, calls
    assert TiledPrediction().extra_inputs == {"tiling", "tiles"}

    # Row-major prompts 0..3 crossfade only where tiles overlap, symmetrically.
    varied = shared | {"tiles": [{"prompt_embeds": torch.tensor(float(i))} for i in range(4)]}  # fmt: skip
    offset = asyncio.run(TiledPrediction().start(velocity)(varied)) - 2 * x
    offset = rearrange(offset, "1 (h w) 1 -> h w", h=6)
    torch.testing.assert_close(offset + offset.flip(0, 1), torch.full((6, 6), 3.0))
    torch.testing.assert_close(offset[0, :2], torch.zeros(2))
    torch.testing.assert_close(offset[0, 4:], torch.ones(2))
    assert 0 < offset[0, 2] < 0.5 < offset[0, 3] < 1, offset[0]

    # Momentum under tiled keeps one history per tile across calls.
    tiled = TiledPrediction(prediction=MomentumPrediction(alpha=1, beta=0))
    predict = tiled.start(velocity)
    asyncio.run(predict(varied))
    second = asyncio.run(predict(varied | {"noisy_latents": x + 1}))
    torch.testing.assert_close(second, 2 * (x + 1) + offset.reshape(1, 36, 1) + 2)

    # No layout passes through. A model leaf refuses a layout it cannot see.
    plain = shared.without("tiling")
    torch.testing.assert_close(asyncio.run(TiledPrediction().start(velocity)(plain)), 2 * x + 7)  # fmt: skip
    for row, prediction, message in (
        (varied | {"tiles": varied["tiles"][:3]}, TiledPrediction(), "plans 4 tiles"),
        (shared, ModelPrediction(), "no `tiled` prediction"),
    ):
        try:
            asyncio.run(prediction.start(velocity)(row))
        except ValueError as error:
            assert message in str(error), error
        else:
            raise AssertionError(f"{message} must be rejected")
    print("[green]tiled: stitching, per-tile conditions and history ok[/green]")
