"""Pack a random cache into tar shards that plans read one shard at a time."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
from typing import Literal

from pydantic import PositiveInt
from rich.progress import Progress

from flow_control.fc2.data.cache.index import IndexEntry, publish
from flow_control.fc2.data.cache.pack import plan_shards, write_shard
from flow_control.fc2.data.cache.reader import SHARDS_DIR, open_cache
from flow_control.fc2.data.cache.writer import empty_directory
from flow_control.fc2.runtime import Entry, current, entry_registry
from flow_control.utils.logging import console, get_logger

logger = get_logger(__name__)


@entry_registry.register("pack")
class Pack(Entry):
    type: Literal["pack"] = "pack"
    input: Path
    """A random cache written by `preprocess`."""
    output: Path
    shard_size: PositiveInt = 480
    """Rows per shard, a multiple of `group_size` (480 = lcm(16, 24) * 10)."""
    group_size: PositiveInt = 16
    """Checked against `shard_size` and recorded. Plans form groups when reading."""
    seed: int = 0
    num_workers: PositiveInt = 8
    """Shards written at the same time, each by its own thread."""
    overwrite: bool = False
    """Replace a non-empty output directory instead of refusing it."""

    async def main(self) -> None:
        if current().world.entries.rank:
            return  # One writer owns the output.
        await asyncio.to_thread(self.pack)

    def pack(self) -> list[IndexEntry]:
        """Blocking: write the shards, then publish `index.jsonl` in shard order."""
        with closing(open_cache(self.input)) as cache:
            if cache.meta["format"] != "random":
                raise ValueError(
                    f"{self.input} is a {cache.meta['format']!r} cache. Pack reads "
                    "a random cache written by preprocess."
                )
            if not cache.entries:
                raise ValueError(f"{self.input} is empty, nothing to pack.")
            if self.shard_size % self.group_size:
                logger.warning(
                    f"shard_size={self.shard_size} is not a multiple of group_size="
                    f"{self.group_size}: every shard but the last ends with a "
                    "partial group."
                )
            empty_directory(self.output, overwrite=self.overwrite)
            (self.output / SHARDS_DIR).mkdir()
            shards = plan_shards(cache.entries, self.shard_size, self.seed)
            with (
                ThreadPoolExecutor(min(self.num_workers, len(shards))) as pool,
                Progress(console=console, transient=True) as progress,
            ):
                task = progress.add_task("Packing shards", total=len(shards))
                written = [
                    pool.submit(write_shard, cache, shard, rows, self.output)
                    for shard, rows in enumerate(shards)
                ]
                for done in as_completed(written):
                    done.result()
                    progress.advance(task)
        entries = [entry for shard in written for entry in shard.result()]
        meta = {
            key: value
            for key, value in cache.meta.items()
            if key not in ("format", "backend", "version", "rows")
        }
        publish(
            self.output,
            entries,
            meta
            | {
                "format": "packed",
                "shard_size": self.shard_size,
                "group_size": self.group_size,
                "seed": self.seed,
                "source": os.path.abspath(self.input),
                "shards": len(shards),
            },
        )
        logger.info(
            f"Packed {len(entries)} rows of {self.input} into {len(shards)} shards "
            f"at {self.output}"
        )
        return entries


if __name__ == "__main__":
    import logging
    import tarfile
    import tempfile
    from typing import Any

    import torch
    from rich import print

    from flow_control.fc2.data.cache.reader import shard_path
    from flow_control.fc2.data.cache.writer import CacheOutput

    generator = torch.Generator().manual_seed(0)
    with tempfile.TemporaryDirectory() as directory:
        source = CacheOutput(path=Path(directory, "random"), backend="lmdb")
        source.prepare()
        for part in range(2):
            writer = source.writer(part)
            for i in range(part, 21, 2):
                size = int(torch.randint(1, 4, (1,), generator=generator))
                writer.write(
                    {
                        "key": f"row-{i:02d}",
                        "cost": size,
                        "latents": torch.randn(2, size, generator=generator),
                    }
                )
            writer.close()
        source.publish({"mode": "training"})

        messages: list[str] = []
        handler = logging.Handler()
        handler.emit = lambda record: messages.append(record.getMessage())
        logger.addHandler(handler)
        output = Path(directory, "packed")

        def pack(**changes: Any) -> list[IndexEntry]:
            return Pack(
                input=source.path, output=output, num_workers=2, **changes
            ).pack()

        pack(shard_size=6, group_size=4)
        assert any("multiple of group_size" in m for m in messages), messages
        try:
            pack()
        except FileExistsError as error:
            print("rejected:", error)
        else:
            raise AssertionError("a packed cache must not be overwritten")
        messages.clear()
        entries = pack(shard_size=8, group_size=4, overwrite=True)
        assert not any("multiple of group_size" in m for m in messages), messages

        packed = open_cache(output)
        assert packed.entries == entries
        assert {k: packed.meta[k] for k in ("format", "mode", "shards", "rows")} == {
            "format": "packed",
            "mode": "training",
            "shards": 3,
            "rows": 21,
        }
        assert "backend" not in packed.meta
        assert packed.meta["source"] == str(source.path)
        assert [e.loc[0] for e in entries if isinstance(e.loc, tuple)] == sorted(
            [0] * 8 + [1] * 8 + [2] * 5
        )
        random = open_cache(source.path)
        for i, entry in enumerate(entries):
            j = next(j for j, e in enumerate(random.entries) if e.key == entry.key)
            assert torch.equal(packed.get(i)["latents"], random.get(j)["latents"])
        random.close()
        with tarfile.open(shard_path(output, 2)) as tar:
            assert tar.getnames() == [f"{e.key}.pt" for e in entries[16:]]
        try:
            Pack(input=output, output=Path(directory, "again")).pack()
        except ValueError as error:
            print("rejected:", error)
        else:
            raise AssertionError("a packed cache is not packed again")
    print("[green]an LMDB cache packs into shards that read back equal[/green]")
