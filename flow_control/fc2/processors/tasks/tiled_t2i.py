"""Text to image sampled in overlapping tiles, each with its own conditions."""

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Self

from pydantic import model_validator

from flow_control.fc2.runtime import Row

from ..base import task_registry
from ..tiles import TileConfig
from .t2i import TextToImageProcessor


@task_registry.register("tiled_t2i")
class TiledTextToImageProcessor(TextToImageProcessor, TileConfig):
    """Adds `tiling` (the layout), `model_image_size` (one tile) and `tiles`,
    one conditioning row per tile in row-major order: the row's own, or one per
    entry of a request's `tiles`. A negative overlay carries negative tiles."""

    task: Literal["tiled_t2i"] = "tiled_t2i"

    @model_validator(mode="after")
    def _check_stride(self) -> Self:
        self.layout(self.preset.stride)
        return self

    async def _tiled(
        self, prepared: Row, sources: Sequence[Mapping[str, Any]] | None
    ) -> Row:
        layout = self.layout(self.preset.stride)
        specs = layout.token_specs(prepared["image_size"])
        size = specs[0].height * layout.stride, specs[0].width * layout.stride
        if sources is None:
            shared = prepared.without("clean_latents", "cost") | {"image_size": size}
            tiles = (shared,) * len(specs)
        else:
            if len(sources) != len(specs):
                raise ValueError(
                    f"Expected {len(specs)} row-major tile prompts, got {len(sources)}."
                )
            for index, source in enumerate(sources):
                if "tiles" in source:
                    raise ValueError("Nested tile conditioning is not supported.")
                declared = source.get("image_size")
                if declared is not None and tuple(declared) != size:
                    raise ValueError(
                        f"Tile {index} image_size must match the layout size {size}."
                    )
            prepare = super().prepare_inference_row
            async with asyncio.TaskGroup() as group:
                jobs = [
                    group.create_task(prepare(Row(source) | {"image_size": size}))
                    for source in sources
                ]
            tiles = tuple(job.result() for job in jobs)
        changes: dict[str, Any] = {
            "tiling": layout.model_dump(),
            "model_image_size": size,
            "tiles": tiles,
        }
        if "negative" in prepared:
            # The whole-image negative overlay also swaps in the negative tiles.
            negative_tiles = tuple(tile | tile["negative"] for tile in tiles)
            changes["negative"] = prepared["negative"] | {"tiles": negative_tiles}
        return prepared | changes

    async def prepare_training_row(self, row: Row) -> Row:
        return await self._tiled(
            await super().prepare_training_row(row), row.get("tiles")
        )

    async def prepare_inference_row(self, row: Row) -> Row:
        return await self._tiled(
            await super().prepare_inference_row(row), row.get("tiles")
        )


if __name__ == "__main__":
    import torch
    from pydantic import ValidationError
    from rich import print
    from torch import Tensor

    from flow_control.fc2.processors import base as package

    @package.preset_registry.register("toy")
    class _Toy(package.BasePreset):
        """A prompt's length as its embeddings; text needs no actor."""

        type: Literal["toy"] = "toy"

        async def encode_prompt(
            self,
            prompt: str,
            images: Sequence[Tensor] = (),
            system_prompt: str | None = None,
        ) -> Row:
            return Row(prompt_embeds=torch.full((1, len(prompt), 4), len(prompt)))

    task = TiledTextToImageProcessor.model_validate(
        {"preset": "toy", "tile_size": 64, "overlap": 16, "save_negative": True}
    )
    request = Row(key="a", prompt="sky", image_size=(96, 112))
    whole = asyncio.run(task.prepare_inference_row(request))
    assert whole["tiling"] == {"tile_size": 64, "overlap": 16, "stride": 16}
    assert whole["model_image_size"] == (64, 64) and len(whole["tiles"]) == 4
    # Every tile shares the row's conditions; negative tiles its negative.
    for tile, negative in zip(whole["tiles"], whole["negative"]["tiles"], strict=True):
        assert tile["image_size"] == negative["image_size"] == (64, 64)
        assert tile["prompt_embeds"] is whole["prompt_embeds"]
        assert negative["prompt_embeds"] is whole["negative"]["prompt_embeds"]
        assert "tiling" not in tile and "tiles" not in tile

    sources = [
        {"prompt": "t" * n, "negative_prompt": "n" * (n + 4)} for n in range(1, 5)
    ]
    varied = asyncio.run(task.prepare_inference_row(request | {"tiles": sources}))
    assert [t["prompt"] for t in varied["tiles"]] == ["t", "tt", "ttt", "tttt"]
    assert [int(t["prompt_embeds"][0, 0, 0]) for t in varied["negative"]["tiles"]] == [
        5,
        6,
        7,
        8,
    ]
    for bad, message in (
        (sources[:3], "Expected 4"),
        ([*sources[:3], {"prompt": "x", "tiles": []}], "Nested"),
        ([*sources[:3], {"prompt": "x", "image_size": (64, 48)}], "Tile 3"),
    ):
        try:
            asyncio.run(task.prepare_inference_row(request | {"tiles": bad}))
        except ValueError as error:
            assert message in str(error), error
        else:
            raise AssertionError(f"{message} must be rejected")
    try:
        TiledTextToImageProcessor.model_validate(
            {"preset": "toy", "tile_size": 72, "overlap": 16}
        )
    except ValidationError as error:
        assert "packed pixel stride (16)" in str(error), error
    else:
        raise AssertionError("a tile off the token grid must be rejected")
    print("[green]tiled_t2i: shared and per-tile conditions, negative tiles ok[/green]")
