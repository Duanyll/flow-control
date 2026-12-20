"""Sources made of other sources."""

import asyncio
from bisect import bisect_right
from collections.abc import AsyncGenerator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from itertools import accumulate
from typing import Literal, Self

from pydantic import ConfigDict, model_validator

from flow_control.fc2.runtime import Row

from ..cache.index import IndexEntry
from ..readers import BaseSource, Reader, Source, source_registry


def _joined(indexes: Sequence[Sequence[IndexEntry]]) -> list[IndexEntry]:
    """The indexes back to back. Shard ids of packed rows are offset by the
    shards of the indexes before them, so no two caches share a shard."""
    joined: list[IndexEntry] = []
    offset = 0
    for index in indexes:
        shards = 0
        for entry in index:
            if isinstance(entry.loc, tuple):
                shard, start, size = entry.loc
                shards = max(shards, shard + 1)
                if offset:
                    entry = replace(entry, loc=(shard + offset, start, size))
            joined.append(entry)
        offset += shards
    return joined


@source_registry.register("concat")
class ConcatSource(BaseSource):
    """Every other field names a source; their rows back to back, in the
    order written. Each source keeps its own `limit` and `attachment_dir`, and
    keys are not rewritten. Sources that are all caches join their indexes."""

    model_config = ConfigDict(extra="allow")
    type: Literal["concat"] = "concat"
    __pydantic_extra__: dict[str, Source]

    @property
    def sources(self) -> dict[str, BaseSource]:
        return self.__pydantic_extra__

    @model_validator(mode="after")
    def _uniform(self) -> Self:
        if not self.sources:
            raise ValueError("concat needs at least one named source")
        if len({source.prepared for source in self.sources.values()}) > 1:
            raise ValueError(
                "concat mixes prepared sources (caches) and raw ones: "
                + ", ".join(
                    f"{name} ({'prepared' if source.prepared else 'raw'})"
                    for name, source in self.sources.items()
                )
                + ". Preprocess the raw sources into a cache first."
            )
        return self

    @property
    def prepared(self) -> bool:
        return all(source.prepared for source in self.sources.values())

    @asynccontextmanager
    async def read(self) -> AsyncGenerator[Reader]:
        async with AsyncExitStack() as stack:
            readers = [
                await stack.enter_async_context(source.open())
                for source in self.sources.values()
            ]
            starts = list(accumulate(map(len, readers), initial=0))

            async def get(index: int) -> Row:
                which = bisect_right(starts, index) - 1
                return await readers[which].get(index - starts[which])

            indexes = [reader.index for reader in readers if reader.index is not None]
            joined = None
            if len(indexes) == len(readers):
                joined = await asyncio.to_thread(_joined, indexes)
            yield Reader(starts[-1], get, joined)


if __name__ == "__main__":
    import tempfile
    from pathlib import Path
    from typing import Any

    import torch
    from pydantic import TypeAdapter
    from rich import print

    from flow_control.fc2 import register_builtins
    from flow_control.fc2.data.cache.writer import CacheWriter
    from flow_control.fc2.data.plans.auto import AutoPlan
    from flow_control.fc2.data.plans.balanced import BalancedPlan
    from flow_control.fc2.data.plans.packed import PackedPlan
    from flow_control.fc2.entries.pack import Pack

    register_builtins()
    adapter = TypeAdapter(Source)

    async def rows(config: dict[str, Any]) -> tuple[Reader, list[Row]]:
        async with adapter.validate_python(config).open() as reader:
            return reader, [await reader.get(i) for i in range(len(reader))]

    async def check(root: Path) -> None:
        a = {"type": "inline", "data": [{"x": i} for i in range(4)], "limit": 3}
        b = {"type": "inline", "data": [{"key": "k", "x": 9}]}
        reader, got = await rows({"type": "concat", "a": a, "b": b, "limit": 3})
        assert reader.index is None
        assert got == [Row(key="0", x=0), Row(key="1", x=1), Row(key="2", x=2)]
        _, got = await rows({"type": "concat", "a": a, "b": b})
        assert [row["key"] for row in got] == ["0", "1", "2", "k"]

        # Caches of 5 and 7 rows, packed into 3 and 4 shards of 2 rows.
        generator = torch.Generator().manual_seed(0)
        random, packed = {}, {}
        for name, count in (("one", 5), ("two", 7)):
            writer = CacheWriter(root / name)
            for i in range(count):
                cost = int(torch.randint(1, 9, (1,), generator=generator))
                x = torch.randn(2, generator=generator)
                writer.write({"key": f"{name}-{i}", "cost": cost, "x": x})
            writer.finish({"mode": "training"})
            output = root / f"{name}-p"
            Pack(input=root / name, output=output, shard_size=2, group_size=2).pack()
            random[name] = {"type": "cache", "path": str(root / name)}
            packed[name] = {"type": "cache", "path": str(output)}

        for children, plan in (
            (random, BalancedPlan()),
            (packed, PackedPlan()),
            ({"one": packed["one"], "two": random["two"]}, BalancedPlan()),
        ):
            joined, got = await rows({"type": "concat", **children})
            parts = [await rows(child) for child in children.values()]
            expected = [row for _, part in parts for row in part]
            assert joined.index is not None and AutoPlan().select(joined) == plan
            assert [row["key"] for row in got] == [row["key"] for row in expected]
            assert all(
                torch.equal(r["x"], e["x"]) for r, e in zip(got, expected, strict=True)
            )
            locs = [entry.loc for entry in joined.index]
            if children is random:
                assert joined.index == [
                    e for part, _ in parts for e in part.index or ()
                ]
            if children is packed:
                assert {loc[0] for loc in locs[:5]} == {0, 1, 2}
                assert {loc[0] for loc in locs[5:]} == {3, 4, 5, 6}
                assert [loc[1:] for loc in locs] == [
                    e.loc[1:] for part, _ in parts for e in part.index or ()
                ]

    with tempfile.TemporaryDirectory() as directory:
        asyncio.run(check(Path(directory)))
    raw, cached = {"type": "inline", "data": [{}]}, {"type": "cache", "path": "."}
    for bad in ({"raw": raw, "cache": cached}, {}):
        try:
            adapter.validate_python({"type": "concat", **bad})
        except ValueError as error:
            print("rejected:", error)
        else:
            raise AssertionError(f"concat of {list(bad)}")
    print("[green]concat: children in order, limits nest, shards stay apart[/green]")
