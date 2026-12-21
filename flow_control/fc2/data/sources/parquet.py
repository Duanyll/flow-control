"""A Parquet table."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from flow_control.fc2.runtime import Row

from ..readers import BaseSource, Reader, keyed, source_registry

SIZE_LIMIT = 1024 * 1024 * 1024  # 1 GB


@source_registry.register("parquet")
class ParquetSource(BaseSource):
    """Records as Python values, keyed by a `key` column, else `__key__`, else
    position. Loaded whole, so at most 1 GB."""

    type: Literal["parquet"] = "parquet"
    path: Path

    def _records(self) -> list[dict[str, Any]]:
        import pyarrow.parquet as pq

        size = self.path.stat().st_size
        if size > SIZE_LIMIT:
            raise ValueError(
                f"{self.path} has {size} bytes; the parquet source loads at most "
                f"{SIZE_LIMIT}. Use the huggingface source with path 'parquet' "
                "instead."
            )
        return pq.read_table(self.path).to_pylist()

    @asynccontextmanager
    async def read(self) -> AsyncGenerator[Reader]:
        records = await asyncio.to_thread(self._records)

        async def get(index: int) -> Row:
            return keyed(records[index], index)

        yield Reader(len(records), get)


if __name__ == "__main__":
    import tempfile

    import pyarrow as pa
    import pyarrow.parquet as pq
    from rich import print

    from flow_control.fc2.data.readers import source_registry as registry

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "rows.parquet"
        table = {
            "__key__": ["x", "y"],
            "prompt": ["a", None],
            "image_size": [[4, 8], [2, 2]],
            "meta": [{"seed": 1}, {"seed": 2}],
        }
        pq.write_table(pa.table(table), path)

        async def check() -> None:
            assert registry.get("parquet") is ParquetSource
            async with ParquetSource(path=path).open() as reader:
                rows = [await reader.get(i) for i in range(len(reader))]
            assert rows == [
                Row(key="x", prompt="a", image_size=(4, 8), meta=Row(seed=1)),
                Row(key="y", prompt=None, image_size=(2, 2), meta=Row(seed=2)),
            ], rows

        asyncio.run(check())
    print(
        "[green]parquet: lists and structs as frozen values, keyed by __key__[/green]"
    )
