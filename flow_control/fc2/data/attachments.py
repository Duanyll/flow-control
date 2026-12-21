"""Turn the raw values of known row fields into what a task reads.

A raw source hands out what its file holds: a path, a JSON string, a decoded
value. The row vocabulary fixes what each field means to every task, so a task
or plugin that introduces a raw field registers its kind here once. A field
nobody registered passes through unchanged.
"""

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from einops import rearrange
from PIL import Image
from torch import Tensor

from flow_control.fc2.runtime import Row
from flow_control.utils.tensor import pil_to_tensor

type Kind = Literal["image", "images", "json", "strings", "rows"]
"""`image`: one `[1, C, H, W]` tensor in `[0, 1]` from a path or an in-memory
image. `images`: a tuple of them, written as `;`-separated paths in tabular
sources. `json`: a value written as a JSON string in tabular sources.
`strings`: a tuple of strings, written as a JSON list or `;`-separated.
`rows`: a tuple of nested rows, written as a JSON list, decoded by this table."""

FIELDS: dict[str, Kind] = {
    "clean_image": "image",
    "control_image": "image",
    "inpaint_image": "image",
    "inpaint_mask": "image",
    "reference_images": "images",
    "layer_images": "images",
    "image_size": "json",
    "num_layers": "json",
    "guidance": "json",
    "tiles": "rows",
}


def register_field(name: str, kind: Kind) -> None:
    """Declare how sources decode a raw field. Call beside the task that reads it."""
    if FIELDS.setdefault(name, kind) != kind:
        raise ValueError(
            f"Row field {name!r} is already registered as {FIELDS[name]!r}"
        )


def _channels_last(image: Tensor) -> bool:
    # FC1's reading of an ambiguous shape: the last axis holds the channels
    # when it has at most 4 entries and the CHW channel axis has more.
    return image.shape[-1] in (1, 2, 3, 4) and image.shape[-3] not in (1, 2, 3, 4)


def _ready(value: Any) -> bool:
    return (
        isinstance(value, Tensor)
        and value.ndim == 4
        and value.is_floating_point()
        and not _channels_last(value)
    )


def image_tensor(value: Image.Image | np.ndarray | Tensor) -> Tensor:
    """An in-memory image as a `[1, C, H, W]` float tensor in `[0, 1]`.

    Arrays and tensors may be CHW, HWC, 1CHW or 1HWC. uint8 is scaled to
    `[0, 1]`, other integers become float32, and a floating tensor keeps its
    dtype, so a bfloat16 image stays one. A tensor already in this form is
    returned as is.
    """
    if isinstance(value, Image.Image):
        return pil_to_tensor(value)
    if isinstance(value, np.ndarray):
        value = torch.from_numpy(value).clone()
    if not isinstance(value, Tensor):
        raise ValueError(f"Cannot read a {type(value).__name__} as an image")
    if value.ndim not in (3, 4):
        raise ValueError(
            f"Expected an image of shape CHW, HWC, 1CHW or 1HWC, got {tuple(value.shape)}"
        )
    if value.ndim == 3:
        value = value.unsqueeze(0)
    if _channels_last(value):
        value = rearrange(value, "b h w c -> b c h w")
    if value.dtype == torch.uint8:
        return value.float() / 255.0
    return value if value.is_floating_point() else value.float()


def _load(path: Path) -> Tensor:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return image_tensor(np.load(path))
    if suffix == ".npz":
        with np.load(path) as archive:
            if len(archive.files) != 1:
                raise ValueError(
                    f"{path} holds arrays {archive.files}; an image attachment holds one"
                )
            return image_tensor(archive[archive.files[0]])
    if suffix in (".pt", ".pth"):
        return image_tensor(torch.load(path, map_location="cpu", weights_only=True))
    with Image.open(path) as image:
        return pil_to_tensor(image)


def _image(value: Any, directory: Path) -> Tensor:
    return _load(directory / value) if isinstance(value, str) else image_tensor(value)


def _images(value: Any, directory: Path) -> tuple[Tensor, ...]:
    if isinstance(value, str):
        value = [part.strip() for part in value.split(";") if part.strip()]
    return tuple(_image(item, directory) for item in value)


def _json(value: Any, directory: Path) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _strings(value: Any, directory: Path) -> Any:
    if not isinstance(value, str):
        return value
    try:
        parsed = json.loads(value)
    except ValueError:
        parsed = None
    if isinstance(parsed, list):
        return tuple(str(item) for item in parsed)
    return tuple(part.strip() for part in value.split(";") if part.strip())


def _rows(value: Any, directory: Path) -> tuple[Row, ...]:
    return tuple(decode(row, directory) for row in _json(value, directory))


def _text(value: Any) -> bool:
    return isinstance(value, str)


def _image_stored(value: Any) -> bool:
    return isinstance(value, str | Image.Image | np.ndarray) or (
        isinstance(value, Tensor) and not _ready(value)
    )


def _images_stored(value: Any) -> bool:
    return _text(value) or (
        isinstance(value, list | tuple) and any(map(_image_stored, value))
    )


def _rows_stored(value: Any) -> bool:
    return _text(value) or (
        isinstance(value, list | tuple) and any(map(pending, value))
    )


_KINDS: dict[Kind, tuple[Callable[[Any], bool], Callable[[Any, Path], Any]]] = {
    "image": (_image_stored, _image),
    "images": (_images_stored, _images),
    "json": (_text, _json),
    "strings": (_text, _strings),
    "rows": (_rows_stored, _rows),
}
"""Per kind: whether a value is still in stored form, and how to decode it."""


def pending(row: Mapping[str, Any]) -> bool:
    """Whether `decode` would change the row: a path or JSON text to read, an
    in-memory image to convert. Inspects shapes and types only, so a row of
    ready values needs no worker thread."""
    return any(
        name in FIELDS and _KINDS[FIELDS[name]][0](value) for name, value in row.items()
    )


def decode(row: Mapping[str, Any], directory: Path) -> Row:
    """Blocking. Relative paths resolve under `directory`; None stays None."""

    def field(name: str, value: Any) -> Any:
        if name not in FIELDS or value is None:
            return value
        try:
            return _KINDS[FIELDS[name]][1](value, directory)
        except Exception as error:
            error.add_note(f"while decoding field {name!r} of row {row.get('key')!r}")
            raise

    return Row({name: field(name, value) for name, value in row.items()})


if __name__ == "__main__":
    import tempfile

    from rich import print

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        rgba = np.random.default_rng(0).integers(0, 256, (8, 12, 4), dtype=np.uint8)
        Image.fromarray(rgba, "RGBA").save(directory / "a.png")
        Image.new("L", (12, 8), 7).save(directory / "gray.png")
        np.save(directory / "hwc.npy", rgba[..., :3])
        torch.save(torch.rand(3, 8, 12), directory / "chw.pt")
        raw = Row(
            key="0",
            prompt="a.png",
            clean_image="a.png",
            control_image=str(directory / "gray.png"),
            inpaint_mask="hwc.npy",
            inpaint_image="chw.pt",
            reference_images="a.png; gray.png",
            layer_images=["a.png", Image.new("RGB", (12, 8)), rgba],
            image_size="[8, 12]",
            num_layers="3",
            tiles='[{"prompt": "t", "image_size": "[8, 12]"}]',
        )
        assert pending(raw) and not pending(Row(key="0", prompt="a.png"))
        row = decode(raw, directory)
        assert row["prompt"] == "a.png" and row["num_layers"] == 3
        assert row["image_size"] == (8, 12) and row["tiles"][0]["image_size"] == (8, 12)
        assert all(
            row[name].shape == (1, channels, 8, 12) and row[name].dtype == torch.float32
            for name, channels in [
                ("clean_image", 4),
                ("control_image", 3),
                ("inpaint_mask", 3),
                ("inpaint_image", 3),
            ]
        )
        assert torch.equal(row["clean_image"], row["layer_images"][2])
        assert torch.equal(row["inpaint_mask"], row["clean_image"][:, :3])
        assert [image.shape[1] for image in row["reference_images"]] == [4, 3]
        assert not pending(row)
        ready = decode(row, Path("/nonexistent"))
        assert ready["clean_image"] is row["clean_image"]
        try:
            decode(Row(key="7", image_size="[4,"), directory)
        except ValueError as error:
            print("rejected:", error, error.__notes__)
        else:
            raise AssertionError("broken JSON must fail")

    # One float image in every layout; integers scale only from uint8.
    chw = torch.rand(3, 5, 7, dtype=torch.bfloat16)
    for layout in ["c h w", "h w c", "1 c h w", "1 h w c"]:
        image = rearrange(chw, f"c h w -> {layout}")
        assert torch.equal(image_tensor(image), chw[None])
        assert _image_stored(image) == (layout != "1 c h w")
    assert image_tensor(torch.full((1, 3, 2, 2), 255, dtype=torch.uint8)).eq(1).all()
    assert image_tensor(np.ones((2, 2, 3), dtype=np.int64)).dtype == torch.float32

    register_field("layer_prompts", "strings")
    for text in ['["a", 1]', "a; 1;", "a;1"]:
        assert decode(Row(layer_prompts=text), Path())["layer_prompts"] == ("a", "1")
    assert not pending(Row(layer_prompts=("a; b",)))
    register_field("clean_image", "image")
    try:
        register_field("clean_image", "json")
    except ValueError as error:
        print("rejected:", error)
    else:
        raise AssertionError("a field has one kind")
    print("[green]paths, in-memory images, JSON and nested rows decode exactly[/green]")
