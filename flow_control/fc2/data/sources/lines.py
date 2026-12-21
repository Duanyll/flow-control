"""A text file of prompts."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from flow_control.fc2.runtime import Row

from ..readers import BaseSource, Reader, source_registry

SIZE_LIMIT = 100 * 1024 * 1024  # 100 MB


@source_registry.register("lines")
class LinesSource(BaseSource):
    """Each non-blank line, stripped, is a `prompt`, keyed by its position
    among them. Loaded whole, so at most 100 MB."""

    type: Literal["lines"] = "lines"
    path: Path

    def _prompts(self) -> list[str]:
        size = self.path.stat().st_size
        if size > SIZE_LIMIT:
            raise ValueError(
                f"{self.path} has {size} bytes; the lines source loads at most "
                f"{SIZE_LIMIT}. Split the file and join the parts with concat."
            )
        with self.path.open(encoding="utf-8") as file:
            return [prompt for line in file if (prompt := line.strip())]

    @asynccontextmanager
    async def read(self) -> AsyncGenerator[Reader]:
        prompts = await asyncio.to_thread(self._prompts)

        async def get(index: int) -> Row:
            return Row(prompt=prompts[index], key=str(index))

        yield Reader(len(prompts), get)


if __name__ == "__main__":
    import tempfile

    from rich import print

    from flow_control.fc2.data.readers import source_registry as registry

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "prompts.txt"
        path.write_text("  a cat \n\n\t\nthe key column\n")

        async def check() -> None:
            assert registry.get("lines") is LinesSource
            async with LinesSource(path=path).open() as reader:
                rows = [await reader.get(i) for i in range(len(reader))]
            assert rows == [
                Row(prompt="a cat", key="0"),
                Row(prompt="the key column", key="1"),
            ], rows

        asyncio.run(check())
    print(
        "[green]lines: blank lines skipped, stripped prompts keyed by position[/green]"
    )
