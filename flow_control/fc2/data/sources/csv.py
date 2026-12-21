"""A CSV table with a header row."""

import asyncio
import csv
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from flow_control.fc2.runtime import Row

from ..readers import BaseSource, Reader, keyed, source_registry


@source_registry.register("csv")
class CsvSource(BaseSource):
    """String fields named by the header, keyed by a `key` column, else
    `__key__`, else position. Attachment fields hold paths or JSON text.
    A blank guidance cell inherits the default."""

    type: Literal["csv"] = "csv"
    path: Path

    def _records(self) -> list[dict[str, str]]:
        with self.path.open(encoding="utf-8") as file:
            reader = csv.DictReader(file)
            records = list(reader)
            if "guidance" in (reader.fieldnames or ()):
                for record in records:
                    if not (record["guidance"] or "").strip():
                        del record["guidance"]
            return records

    @asynccontextmanager
    async def read(self) -> AsyncGenerator[Reader]:
        records = await asyncio.to_thread(self._records)

        async def get(index: int) -> Row:
            return keyed(records[index], index)

        yield Reader(len(records), get)


if __name__ == "__main__":
    import tempfile

    from rich import print

    from flow_control.fc2.data.readers import source_registry as registry

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "table.csv"
        path.write_text('prompt,__key__,image_size\n"a, quoted",d0,"[8, 16]"\nb,d1,\n')

        async def check() -> None:
            assert registry.get("csv") is CsvSource
            async with CsvSource(path=path).read() as reader:
                rows = [await reader.get(i) for i in range(len(reader))]
            assert rows == [
                Row(key="d0", prompt="a, quoted", image_size="[8, 16]"),
                Row(key="d1", prompt="b", image_size=""),
            ], rows
            async with CsvSource(path=path, limit=1).open() as reader:
                assert len(reader) == 1
                assert (await reader.get(0))["image_size"] == (8, 16)

            path.write_text("prompt,guidance\na,0\nb,2.5\nc,\nd\n")
            async with CsvSource(path=path).open() as reader:
                rows = [await reader.get(i) for i in range(len(reader))]
                assert rows[0]["guidance"] == 0 and rows[1]["guidance"] == 2.5
                assert "guidance" not in rows[2] and "guidance" not in rows[3]

        asyncio.run(check())
    print("[green]csv: quoted fields kept as text, keyed, decoded on open[/green]")
