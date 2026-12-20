"""Turn the raw values of known row fields into what a task reads.

A raw source hands out what its file holds: a path, a JSON string, a decoded
value. The row vocabulary fixes what each field means to every task, so a task
that introduces a raw field registers its kind here once. A field nobody
registered passes through unchanged.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from flow_control.fc2.runtime import Row
from flow_control.utils.tensor import pil_to_tensor

type Kind = Literal["image", "images", "json"]
"""`image`: one `[1, C, H, W]` tensor in `[0, 1]`. `images`: a tuple of them.
`json`: a value written as a JSON string in tabular sources."""

FIELDS: dict[str, Kind] = {"clean_image": "image", "image_size": "json"}


def register_field(name: str, kind: Kind) -> None:
    """Declare how sources decode a raw field. Call beside the task that reads it."""
    if FIELDS.setdefault(name, kind) != kind:
        raise ValueError(
            f"Row field {name!r} is already registered as {FIELDS[name]!r}"
        )


def _image(value: Any, directory: Path) -> Any:
    if isinstance(value, str):
        with Image.open(directory / value) as image:
            return pil_to_tensor(image)
    return value


def _images(value: Any, directory: Path) -> Any:
    if isinstance(value, str):
        value = [part.strip() for part in value.split(";") if part.strip()]
    return tuple(_image(item, directory) for item in value)


def _json(value: Any, directory: Path) -> Any:
    return json.loads(value) if isinstance(value, str) else value


_DECODERS = {"image": _image, "images": _images, "json": _json}


def _stored(value: Any) -> bool:
    return isinstance(value, str) or (
        isinstance(value, list | tuple) and any(isinstance(v, str) for v in value)
    )


def pending(row: Mapping[str, Any]) -> bool:
    """Whether `decode` would read a file or parse text. A row of ready values
    needs no worker thread."""
    return any(name in FIELDS and _stored(value) for name, value in row.items())


def decode(row: Mapping[str, Any], directory: Path) -> Row:
    """Blocking. Relative paths resolve under `directory`."""
    return Row(
        {
            name: _DECODERS[FIELDS[name]](value, directory)
            if name in FIELDS and value is not None
            else value
            for name, value in row.items()
        }
    )


if __name__ == "__main__":
    import tempfile

    from rich import print

    with tempfile.TemporaryDirectory() as directory:
        Image.new("RGB", (6, 4), (255, 0, 0)).save(Path(directory, "a.png"))
        raw = {
            "key": "0",
            "prompt": "p",
            "clean_image": "a.png",
            "image_size": "[4, 6]",
        }
        assert pending(raw) and not pending({"key": "0", "prompt": "a.png"})
        row = decode(raw, Path(directory))
        assert row["clean_image"].shape == (1, 3, 4, 6)
        assert row["image_size"] == (4, 6) and row["prompt"] == "p"
        ready = decode(row, Path("/nonexistent"))
        assert ready["clean_image"] is row["clean_image"]
    register_field("clean_image", "image")
    try:
        register_field("clean_image", "json")
    except ValueError as error:
        print("rejected:", error)
    else:
        raise AssertionError("a field has one kind")
    print("[green]paths and JSON strings decode; other fields pass through[/green]")
