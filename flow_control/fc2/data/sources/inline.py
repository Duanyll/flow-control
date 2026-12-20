"""Rows written in the config."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Literal

from pydantic import Field, JsonValue

from flow_control.fc2.runtime import Row

from ..readers import BaseSource, Reader, keyed, source_registry


@source_registry.register("inline")
class InlineSource(BaseSource):
    """JSON records, keyed by their `key`, else `__key__`, else position."""

    type: Literal["inline"] = "inline"
    data: tuple[dict[str, JsonValue], ...] = Field(min_length=1)

    @asynccontextmanager
    async def read(self) -> AsyncGenerator[Reader]:
        async def get(index: int) -> Row:
            return keyed(self.data[index], index)

        yield Reader(len(self.data), get)
