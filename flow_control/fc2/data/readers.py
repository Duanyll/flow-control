"""Data sources return immutable rows. Preparation runs on the caller's event loop."""

import asyncio
from abc import ABC, abstractmethod
from base64 import urlsafe_b64encode
from collections.abc import AsyncGenerator, Callable, Coroutine
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

import torch
from PIL import Image
from pydantic import Field, JsonValue, SerializeAsAny

from flow_control.fc2.runtime import Config, Row
from flow_control.utils.registry import Registry, RegistryUnion
from flow_control.utils.tensor import pil_to_tensor

from .cache import KEY_PATTERN, open_cache


@dataclass(frozen=True, slots=True)
class Reader:
    size: int
    get: Callable[[int], Coroutine[Any, Any, Row]]

    def __len__(self) -> int:
        return self.size

    def map(self, prepare: Callable[[Row], Coroutine[Any, Any, Row]]) -> "Reader":
        async def get(index: int) -> Row:
            return await prepare(await self.get(index))

        return Reader(self.size, get)


class BaseSource(Config, ABC):
    """A prepared source already supplies model inputs, e.g. an offline cache."""

    prepared: ClassVar[bool] = False

    @abstractmethod
    def open(self) -> AbstractAsyncContextManager[Reader]: ...


source_registry = Registry("fc2.source", base=BaseSource)
Source = SerializeAsAny[Annotated[BaseSource, RegistryUnion(source_registry, "type")]]


@source_registry.register("inline")
class InlineSource(BaseSource):
    """JSON rows, keyed by position unless the caller supplies a stable key."""

    type: Literal["inline"] = "inline"
    rows: tuple[dict[str, JsonValue], ...] = Field(min_length=1)

    @asynccontextmanager
    async def open(self) -> AsyncGenerator[Reader]:
        async def get(index: int) -> Row:
            return Row({"key": str(index), **self.rows[index]})

        yield Reader(len(self.rows), get)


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
    async def open(self) -> AsyncGenerator[Reader]:
        files = await asyncio.to_thread(self._files)

        async def get(index: int) -> Row:
            return await asyncio.to_thread(self._read, *files[index])

        yield Reader(len(files), get)


@source_registry.register("cache")
class CacheSource(BaseSource):
    type: Literal["cache"] = "cache"
    path: Path
    prepared = True

    @asynccontextmanager
    async def open(self) -> AsyncGenerator[Reader]:
        store = await asyncio.to_thread(open_cache, self.path)

        async def get(index: int) -> Row:
            return Row(await asyncio.to_thread(store.get, index))

        try:
            yield Reader(len(store), get)
        finally:
            await asyncio.to_thread(store.close)
