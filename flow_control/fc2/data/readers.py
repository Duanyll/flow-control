"""Data sources return immutable rows. Preparation runs on the caller's event loop."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable, Coroutine, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from pydantic import PositiveInt, SerializeAsAny

from flow_control.fc2.runtime import Config, Row
from flow_control.utils.registry import Registry, RegistryUnion

from .attachments import decode, pending
from .cache.index import IndexEntry


@dataclass(frozen=True, slots=True)
class Reader:
    """A sized view with async indexed access. Rows are read on demand."""

    size: int
    get: Callable[[int], Coroutine[Any, Any, Row]]
    index: Sequence[IndexEntry] | None = None
    """What a plan may know about each row without reading it: key, cost,
    shape signature, image size and location. None when only reading a row
    tells, as for a raw source."""

    def __len__(self) -> int:
        return self.size

    def map(self, prepare: Callable[[Row], Coroutine[Any, Any, Row]]) -> "Reader":
        """The same rows through `prepare`. Planning metadata describes the
        stored row and stays."""

        async def get(index: int) -> Row:
            return await prepare(await self.get(index))

        return Reader(self.size, get, self.index)

    def take(self, limit: int | None) -> "Reader":
        """The first `limit` rows."""
        if limit is None or limit >= self.size:
            return self
        index = None if self.index is None else self.index[:limit]
        return Reader(limit, self.get, index)


class BaseSource(Config, ABC):
    """A member implements `read`. Consumers call `open`."""

    limit: PositiveInt | None = None
    """Use only the first rows."""
    attachment_dir: Path = Path(".")
    """Relative attachment paths of raw rows resolve here."""

    @property
    def prepared(self) -> bool:
        """A prepared source already supplies model inputs, as an offline cache does."""
        return False

    @abstractmethod
    def read(self) -> AbstractAsyncContextManager[Reader]:
        """Every row as stored, with a stable `key`."""

    @asynccontextmanager
    async def open(self) -> AsyncGenerator[Reader]:
        """Rows ready for a task: attachments of raw rows decoded, `limit` applied."""
        async with self.read() as reader:
            if not self.prepared:
                reader = reader.map(self._decode)
            yield reader.take(self.limit)

    async def _decode(self, row: Row) -> Row:
        if not pending(row):
            return row
        return await asyncio.to_thread(decode, row, self.attachment_dir)


source_registry = Registry("fc2.source", base=BaseSource)
Source = SerializeAsAny[Annotated[BaseSource, RegistryUnion(source_registry, "type")]]


def keyed(fields: Mapping[str, Any], position: int) -> Row:
    """A record of a table or list as a row: keyed by its `key` field, else by
    `__key__`, else by its position. `__key__` never stays in the row."""
    record = dict(fields)
    fallback = record.pop("__key__", str(position))
    return Row({"key": fallback, **record})


if __name__ == "__main__":
    from rich import print

    from flow_control.fc2.data import readers as package

    class _Squares(package.BaseSource):
        @asynccontextmanager
        async def read(self) -> AsyncGenerator[Reader]:
            async def get(index: int) -> Row:
                return Row(key=str(index), value=index * index, image_size="[8, 8]")

            index = [IndexEntry(str(i), 10 - i, "", None, str(i)) for i in range(5)]
            yield Reader(5, get, index)

    async def check() -> None:
        async def double(row: Row) -> Row:
            return row | {"value": 2 * row["value"]}

        async with _Squares(limit=3).open() as reader:
            rows = reader.map(double)
            assert len(rows) == 3 and rows.index is not None
            assert [entry.cost for entry in rows.index] == [10, 9, 8]
            row = await rows.get(2)
            assert row["value"] == 8 and row["image_size"] == (8, 8)

    asyncio.run(check())
    records = [{"key": "a", "__key__": "b"}, {"__key__": "b", "x": 1}, {"x": 2}]
    rows = [package.keyed(record, i) for i, record in enumerate(records)]
    assert rows == [Row(key="a"), Row(key="b", x=1), Row(key="2", x=2)], rows
    print("[green]limit, decoding and index survive map; records are keyed[/green]")
