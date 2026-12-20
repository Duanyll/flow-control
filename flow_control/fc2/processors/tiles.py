"""Square tile layout configured on tiled tasks and stored in rows."""

from typing import Self

from pydantic import NonNegativeInt, PositiveInt, model_validator

from flow_control.fc2.runtime import Config
from flow_control.utils.tiling import TileLayout


class TileConfig(Config):
    """Tile edge and minimum overlap in pixels, multiples of the packed stride."""

    tile_size: PositiveInt = 1024
    overlap: NonNegativeInt = 128

    @model_validator(mode="after")
    def _check_geometry(self) -> Self:
        if self.overlap >= self.tile_size:
            raise ValueError(
                "tile_size must be positive with 0 <= overlap < tile_size."
            )
        return self

    def layout(self, stride: int) -> TileLayout:
        """The layout on a token grid of `stride` pixels, stored as `tiling`."""
        if self.tile_size % stride or self.overlap % stride:
            raise ValueError(
                f"tile_size and overlap must be multiples of the packed pixel stride ({stride})."
            )
        return TileLayout(tile_size=self.tile_size, overlap=self.overlap, stride=stride)


if __name__ == "__main__":
    from pydantic import ValidationError
    from rich import print

    layout = TileConfig(tile_size=64, overlap=16).layout(16)
    # 6 x 7 tokens: two rows and two columns of 4-token tiles, flush with the
    # borders and overlapping by at least one token.
    specs = layout.token_specs((96, 112))
    assert [(s.top, s.left, s.height, s.width) for s in specs] == [
        (0, 0, 4, 4),
        (0, 3, 4, 4),
        (2, 0, 4, 4),
        (2, 3, 4, 4),
    ], specs
    # An image smaller than a tile is one tile of its own size.
    assert [(s.height, s.width) for s in layout.token_specs((48, 32))] == [(3, 2)]
    assert TileLayout.model_validate(layout.model_dump()) == layout
    for bad in ({"tile_size": 64, "overlap": 64}, {"overlap": -1}, {"tile_size": 0}):
        try:
            TileConfig.model_validate(bad)
        except ValidationError as error:
            print(f"rejected {bad}: {error.errors()[0]['msg']}")
        else:
            raise AssertionError(f"{bad} must be rejected")
    try:
        TileConfig(tile_size=64, overlap=8).layout(16)
    except ValueError as error:
        print(f"rejected: {error}")
    else:
        raise AssertionError("an overlap off the token grid must be rejected")
    print("[green]tiles: geometry, stride and layout ok[/green]")
