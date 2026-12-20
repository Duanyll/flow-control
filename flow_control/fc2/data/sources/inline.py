"""Rows written in the config."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Literal

from pydantic import Field, JsonValue

from flow_control.fc2.runtime import Row

from ..readers import BaseSource, Reader, source_registry


@source_registry.register("inline")
class InlineSource(BaseSource):
    """JSON rows, keyed by position unless the caller supplies a stable key."""

    type: Literal["inline"] = "inline"
    rows: tuple[dict[str, JsonValue], ...] = Field(min_length=1)

    @asynccontextmanager
    async def read(self) -> AsyncGenerator[Reader]:
        async def get(index: int) -> Row:
            return Row({"key": str(index), **self.rows[index]})

        yield Reader(len(self.rows), get)
