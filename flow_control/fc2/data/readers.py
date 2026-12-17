"""Prepared rows have the same interface on either side of materialization."""

import asyncio
from base64 import urlsafe_b64encode
from collections.abc import AsyncGenerator, Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import SerializeAsAny

from flow_control.data import LmdbStore, PackedStore, open_cache
from flow_control.data.rows import KEY_PATTERN
from flow_control.data.sources.plain_directory import PlainDirectorySource
from flow_control.fc2.processors import Processor
from flow_control.fc2.runtime import Config, Row
from flow_control.utils.registry import Registry, RegistryUnion


@dataclass(frozen=True, slots=True)
class Reader:
    size: int
    get: Callable[[int], Coroutine[Any, Any, Row]]

    def __len__(self) -> int:
        return self.size


class BaseData(Config):
    def open(self) -> AbstractAsyncContextManager[Reader]:
        raise NotImplementedError


data_registry = Registry("fc2.data", base=BaseData)
Data = SerializeAsAny[Annotated[BaseData, RegistryUnion(data_registry, "type")]]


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


class Images(Config):
    """An image and a same-stem caption file, keyed by image filename."""

    type: Literal["plain_directory"] = "plain_directory"
    path: str
    is_rgba: bool | None = None

    def open(self) -> PlainDirectorySource:
        source = PlainDirectorySource(self.path, self.is_rgba)
        # finalize_cache sorts by key. Give online training the same order.
        source.image_files.sort(key=_image_key)
        return source


@data_registry.register("map")
class MapRows(BaseData):
    type: Literal["map"] = "map"
    source: Images
    transform: Processor

    @asynccontextmanager
    async def open(self) -> AsyncGenerator[Reader]:
        source = await asyncio.to_thread(self.source.open)

        async def get(index: int) -> Row:
            item = await asyncio.to_thread(source.__getitem__, index)
            item["key"] = _image_key(item["key"])
            return await self.transform(Row(item))

        yield Reader(len(source), get)


@data_registry.register("cache")
class Cache(BaseData):
    type: Literal["cache"] = "cache"
    path: str

    @asynccontextmanager
    async def open(self) -> AsyncGenerator[Reader]:
        store = await asyncio.to_thread(open_cache, self.path)
        # Directory reads are independent. The FC1 packed reader seeks on shared
        # file handles, and the LMDB reader lazily opens one environment.
        pool = (
            ThreadPoolExecutor(max_workers=1)
            if isinstance(store, PackedStore | LmdbStore)
            else None
        )
        loop = asyncio.get_running_loop()

        async def get(index: int) -> Row:
            return Row(await loop.run_in_executor(pool, store.get, index))

        try:
            yield Reader(len(store), get)
        finally:
            if pool is not None:
                await asyncio.to_thread(pool.shutdown, cancel_futures=True)
            if isinstance(store, PackedStore | LmdbStore):
                await asyncio.to_thread(store.close)
