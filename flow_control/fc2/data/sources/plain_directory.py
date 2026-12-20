"""A directory of images with same-stem caption files."""

import asyncio
from base64 import urlsafe_b64encode
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import torch
from PIL import Image

from flow_control.fc2.runtime import Row
from flow_control.utils.tensor import pil_to_tensor

from ..cache.index import KEY_PATTERN
from ..readers import BaseSource, Reader, source_registry


def _image_key(name: str) -> str:
    # Every unescaped filename has an extension. Base64url contains no dot.
    key = (
        name
        if KEY_PATTERN.fullmatch(name)
        else urlsafe_b64encode(name.encode()).decode().rstrip("=")
    )
    if len(key) > 252:  # directory caches append ".pt" to the filename
        raise ValueError(
            f"Shorten image filename {name!r}: cache key exceeds 252 bytes"
        )
    return key


@source_registry.register("plain_directory")
class PlainDirectorySource(BaseSource):
    """An image and a same-stem caption file, keyed by image filename."""

    type: Literal["plain_directory"] = "plain_directory"
    path: Path
    is_rgba: bool | None = None

    def _files(self) -> list[tuple[str, Path]]:
        # Match the key order published by the cache writer.
        return sorted(
            (_image_key(path.name), path)
            for path in self.path.iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.is_file()
        )

    def _read(self, key: str, path: Path) -> Row:
        with Image.open(path) as image:
            pixels = (
                image
                if self.is_rgba is None
                else image.convert("RGBA" if self.is_rgba else "RGB")
            )
            clean = pil_to_tensor(pixels).to(torch.bfloat16)
        caption = path.with_suffix(".txt")
        prompt = (
            caption.read_text(encoding="utf-8").strip() if caption.is_file() else None
        )
        return Row(key=key, clean_image=clean, prompt=prompt)

    @asynccontextmanager
    async def read(self) -> AsyncGenerator[Reader]:
        files = await asyncio.to_thread(self._files)

        async def get(index: int) -> Row:
            return await asyncio.to_thread(self._read, *files[index])

        yield Reader(len(files), get)
