"""A JSON Lines file of objects."""

import asyncio
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from flow_control.fc2.runtime import Row

from ..readers import BaseSource, Reader, keyed, source_registry

SIZE_LIMIT = 100 * 1024 * 1024  # 100 MB


@source_registry.register("jsonl")
class JsonlSource(BaseSource):
    """One JSON object per non-blank line, keyed by its `key`, else `__key__`,
    else its position among the objects. Loaded whole, so at most 100 MB."""

    type: Literal["jsonl"] = "jsonl"
    path: Path

    def _records(self) -> list[dict[str, Any]]:
        size = self.path.stat().st_size
        if size > SIZE_LIMIT:
            raise ValueError(
                f"{self.path} has {size} bytes; the jsonl source loads at most "
                f"{SIZE_LIMIT}. Use the huggingface source with path 'json' instead."
            )
        records = []
        with self.path.open(encoding="utf-8") as file:
            for number, line in enumerate(file, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(
                        f"Line {number} of {self.path} holds a JSON "
                        f"{type(record).__name__}, not an object"
                    )
                records.append(record)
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
        path = Path(directory) / "rows.jsonl"
        path.write_text(
            '{"key": "a", "__key__": "x", "tags": [1, {"b": 2}]}\n'
            "\n   \n"
            '{"__key__": "y", "image_size": [4, 8]}\n'
            '{"prompt": "p"}\n'
        )

        async def check() -> None:
            assert registry.get("jsonl") is JsonlSource
            async with JsonlSource(path=path).read() as reader:
                rows = [await reader.get(i) for i in range(len(reader))]
            assert rows == [
                Row(key="a", tags=(1, Row(b=2))),
                Row(key="y", image_size=(4, 8)),
                Row(key="2", prompt="p"),
            ], rows
            path.write_text('{"a": 1}\n[1, 2]\n')
            try:
                async with JsonlSource(path=path).read():
                    raise AssertionError("a JSON list must be rejected")
            except ValueError as error:
                print("rejected:", error)

        asyncio.run(check())
    print("[green]jsonl: blank lines skipped, keyed, nested values frozen[/green]")
