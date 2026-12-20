"""One sub-directory per row: `index.json` and the files it references."""

import asyncio
import json
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image

from flow_control.fc2.runtime import Row
from flow_control.utils.logging import get_logger
from flow_control.utils.tensor import pil_to_tensor

from ..readers import BaseSource, Reader, source_registry

logger = get_logger(__name__)


def _tuple(record: dict[str, Any]) -> Any:
    if record.get("__type__") == "tuple":
        return tuple(record["value"])
    return record


def _file(marker: dict[str, Any], directory: Path) -> Any:
    """What a `{"__type__": ..., "file": ...}` marker references. Any other
    marker stays as written."""
    kind = marker["__type__"]
    if "file" not in marker or kind not in ("tensor", "image", "ndarray"):
        return marker
    path = directory / marker["file"]
    if kind == "image":
        with Image.open(path) as image:
            return pil_to_tensor(image)
    if kind == "ndarray":
        return np.load(path)
    tensor = torch.load(path, weights_only=True, map_location="cpu")
    dtype = getattr(torch, str(marker.get("dtype", "")).split(".")[-1], None)
    if tensor.is_floating_point() and isinstance(dtype, torch.dtype):
        return tensor.to(dtype)
    return tensor


def _load(value: Any, directory: Path) -> Any:
    """Replace every file marker by the value it references."""
    if isinstance(value, list | tuple):
        return type(value)(_load(item, directory) for item in value)
    if not isinstance(value, dict):
        return value
    if "__type__" in value:
        return _file(value, directory)
    return {name: _load(item, directory) for name, item in value.items()}


@source_registry.register("raw_directory")
class RawDirectorySource(BaseSource):
    """Rows keyed by sub-directory name, in name order.

    ```
    path/
        key_1/
            index.json   # the row; a special value references a file beside it
            tensor_0.pt  # {"__type__": "tensor", "file": ..., "dtype": "torch.bfloat16"}
            image_0.png  # {"__type__": "image", "file": ...}
            array_0.npy  # {"__type__": "ndarray", "file": ...}
        key_2/
    ```

    `{"__type__": "tuple", "value": [...]}` is a tuple; a floating tensor is
    cast to its `dtype`. FC1 wrote this layout before its cache rework.
    """

    type: Literal["raw_directory"] = "raw_directory"
    path: Path
    allowed_fields: tuple[str, ...] | None = None
    """Keep only these fields of `index.json`."""

    def _keys(self) -> list[str]:
        with os.scandir(self.path) as entries:
            return sorted(entry.name for entry in entries if entry.is_dir())

    def _read(self, key: str) -> Row:
        directory = self.path / key
        index = directory / "index.json"
        if not index.exists():
            logger.warning(f"{index} is missing; row {key!r} holds only its key")
            return Row(key=key)
        with index.open(encoding="utf-8") as file:
            fields = _load(json.load(file, object_hook=_tuple), directory)
        if self.allowed_fields is not None:
            fields = {k: fields[k] for k in self.allowed_fields if k in fields}
        fields.pop("__key__", None)
        return Row(fields | {"key": key})

    @asynccontextmanager
    async def read(self) -> AsyncGenerator[Reader]:
        keys = await asyncio.to_thread(self._keys)

        async def get(index: int) -> Row:
            return await asyncio.to_thread(self._read, keys[index])

        yield Reader(len(keys), get)


if __name__ == "__main__":
    import tempfile

    from rich import print

    from flow_control.fc2.data.readers import source_registry as registry

    generator = torch.Generator().manual_seed(0)
    latents = torch.randn(1, 4, 8, generator=generator).to(torch.bfloat16)
    mask = torch.randint(0, 2, (3, 3), generator=generator, dtype=torch.int64)
    array = np.arange(6, dtype=np.float16).reshape(2, 3)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        row = root / "b-row"
        row.mkdir(parents=True)
        torch.save(latents.float(), row / "tensor_0.pt")
        torch.save(mask, row / "tensor_1.pt")
        Image.new("RGB", (5, 4), (255, 0, 0)).save(row / "image_0.png")
        np.save(row / "array_0.npy", array)
        record = {
            "__key__": "ignored",
            "prompt": "a red square",
            "clean_latents": {
                "__type__": "tensor",
                "file": "tensor_0.pt",
                "dtype": "torch.bfloat16",
            },
            "mask": {"__type__": "tensor", "file": "tensor_1.pt", "dtype": "float32"},
            "control_image": {"__type__": "image", "file": "image_0.png"},
            "depth": {"__type__": "ndarray", "file": "array_0.npy"},
            "size": {"__type__": "tuple", "value": [4, 5]},
            "layers": [
                {
                    "__type__": "tuple",
                    "value": [{"__type__": "image", "file": "image_0.png"}],
                }
            ],
            "unknown": {"__type__": "blob", "file": "x"},
        }
        (row / "index.json").write_text(json.dumps(record))
        (root / "a-empty").mkdir()
        (root / "stray.txt").write_text("not a row")

        async def check() -> None:
            source = registry.get("raw_directory")
            assert source is RawDirectorySource
            async with RawDirectorySource(path=root).open() as reader:
                assert len(reader) == 2 and reader.index is None
                empty, full = [await reader.get(i) for i in range(2)]
            assert empty == Row(key="a-empty")
            assert full["key"] == "b-row" and "__key__" not in full
            assert full["clean_latents"].dtype == torch.bfloat16
            assert torch.equal(full["clean_latents"], latents)
            assert full["mask"].dtype == torch.int64 and torch.equal(full["mask"], mask)
            assert full["control_image"].shape == (1, 3, 4, 5)
            assert isinstance(full["depth"], np.ndarray)
            assert np.array_equal(full["depth"], array)
            assert full["size"] == (4, 5) and full["unknown"]["__type__"] == "blob"
            assert full["layers"][0][0].shape == (1, 3, 4, 5)
            picked = RawDirectorySource(path=root, allowed_fields=("size", "key", "x"))
            async with picked.open() as reader:
                assert await reader.get(1) == Row(key="b-row", size=(4, 5))

        asyncio.run(check())
    print("[green]raw_directory: markers load, tuples freeze, keys are names[/green]")
