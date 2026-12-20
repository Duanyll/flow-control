"""Prepared rows from a directory, LMDB or packed cache."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from flow_control.fc2.runtime import Row

from ..cache.reader import open_cache
from ..readers import BaseSource, Reader, source_registry


@source_registry.register("cache")
class CacheSource(BaseSource):
    type: Literal["cache"] = "cache"
    path: Path

    @property
    def prepared(self) -> bool:
        return True

    @asynccontextmanager
    async def read(self) -> AsyncGenerator[Reader]:
        store = await asyncio.to_thread(open_cache, self.path)

        async def get(index: int) -> Row:
            return Row(await asyncio.to_thread(store.get, index))

        try:
            yield Reader(len(store), get, store.entries)
        finally:
            await asyncio.to_thread(store.close)
