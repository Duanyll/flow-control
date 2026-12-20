"""FLUX.1 Kontext: reference latents follow the generated image in the sequence."""

from __future__ import annotations

from typing import ClassVar, Literal

import torch
from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry

from ...loader import ModelLoader
from .base import Flux1DiT, grid, image_ids


@actor_registry.register("flux1_kontext")
class Flux1KontextDiT(Flux1DiT):
    """Reference `i` (from 1) of `reference_sizes` sits at rotary index
    `i * pe_index_scale`. `pe_mode` places its rows and columns: `"3d"` from
    the origin; `"diagonal"` past the generated image's size in pixels and
    the earlier references' tokens; `"stacked"` below the earlier references,
    or to their right when the stack would grow taller than it would grow
    wide."""

    type: Literal["flux1_kontext"] = "flux1_kontext"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="black-forest-labs/FLUX.1-Kontext-dev",
        subfolder="transformer",
    )
    pe_mode: Literal["3d", "diagonal", "stacked"] = "3d"
    pe_index_scale: int = 1
    runtime_fields: ClassVar[frozenset[str]] = Flux1DiT.runtime_fields | {
        "pe_mode",
        "pe_index_scale",
    }
    condition_keys: ClassVar[frozenset[str]] = Flux1DiT.condition_keys | {
        "reference_latents",
        "reference_sizes",
    }

    def _layout(self, row: Row) -> tuple:
        sizes = tuple(tuple(size) for size in row["reference_sizes"])
        return *super()._layout(row), sizes

    def _padding(self) -> Row:
        return super()._padding() | {"reference_latents": (), "reference_sizes": ()}

    def _hidden_states(self, rows: list[Row], x: Tensor) -> Tensor:
        # The rows of a forward have equal reference sizes; collate per reference.
        references = [
            torch.cat(latents).to(x.dtype)
            for latents in zip(*(row["reference_latents"] for row in rows), strict=True)
        ]
        return torch.cat([x, *references], dim=1)

    def _image_ids(self, row: Row, device: torch.device) -> Tensor:
        ids = [super()._image_ids(row, device)]
        height, width = row["image_size"]
        # Rows and columns the earlier references take.
        down = right = index = 0
        for size in row["reference_sizes"]:
            h, w = tokens = grid(size)
            index += self.pe_index_scale
            offset = (0, 0)
            if self.pe_mode == "diagonal":
                offset = (height + down, width + right)
                down, right = down + h, right + w
            elif self.pe_mode == "stacked":
                offset = (0, right) if h + down > w + right else (down, 0)
                down = max(down, h + offset[0])
                right = max(right, w + offset[1])
            ids.append(image_ids(tokens, index, offset, device))
        return torch.cat(ids)


if __name__ == "__main__":
    from rich import print

    def placed(mode: Literal["3d", "diagonal", "stacked"], scale: int = 1) -> list:
        """(index, first row, first column, rows, columns) of each image."""
        dit = Flux1KontextDiT(pe_mode=mode, pe_index_scale=scale)
        sizes = ((32, 64), (64, 32), (32, 32))
        ids = dit._image_ids(
            Row(image_size=(48, 32), reference_sizes=sizes), torch.device("cpu")
        )
        out, start = [], 0
        for h, w in [grid((48, 32)), *map(grid, sizes)]:
            block = ids[start : start + h * w].reshape(h, w, 3)
            assert block[..., 0].eq(block[0, 0, 0]).all()
            first, last = block[0, 0].int().tolist(), block[-1, -1].int().tolist()
            assert last[1:] == [first[1] + h - 1, first[2] + w - 1]
            out.append((*first, h, w))
            start += h * w
        assert start == len(ids)
        return out

    # Target 3 x 2 tokens, references 2 x 4, 4 x 2 and 2 x 2.
    assert placed("3d", 2) == [(0, 0, 0, 3, 2), (2, 0, 0, 2, 4), (4, 0, 0, 4, 2), (6, 0, 0, 2, 2)]  # fmt: skip
    # Diagonal starts at the target's size in pixels, then steps by tokens.
    assert placed("diagonal") == [(0, 0, 0, 3, 2), (1, 48, 32, 2, 4), (2, 50, 36, 4, 2), (3, 54, 38, 2, 2)]  # fmt: skip
    # Stacked: the second goes below the first (2 x 4), the third beside both (6 x 4).
    assert placed("stacked") == [(0, 0, 0, 3, 2), (1, 0, 0, 2, 4), (2, 2, 0, 4, 2), (3, 0, 4, 2, 2)]  # fmt: skip
    print("[green]flux1_kontext: reference positions per pe_mode[/green]")
