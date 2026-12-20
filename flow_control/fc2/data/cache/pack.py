"""Packed cache: uncompressed tar shards of random rows, each sorted by cost.

A shard is a megabatch: rows a plan reads together sit in one file. The last
shard may be short; plans add any padding when reading.
"""

import io
import tarfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import torch

from .index import IndexEntry
from .reader import CacheReader, shard_path
from .writer import serialize


def plan_shards(
    entries: Sequence[IndexEntry], shard_size: int, seed: int
) -> list[list[int]]:
    """A seeded permutation of the rows cut into shards of `shard_size`, each
    sorted by `(cost, sig)`."""
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(entries), generator=generator).tolist()
    return [
        sorted(order[start : start + shard_size], key=lambda i: entries[i].order)
        for start in range(0, len(order), shard_size)
    ]


def write_shard(
    cache: CacheReader, shard: int, rows: Sequence[int], root: Path
) -> list[IndexEntry]:
    """Members `<key>.pt` in the order of `rows`. Each returned entry's `loc`
    points at the member data, so reading a row is one seek."""
    entries = []
    with tarfile.open(shard_path(root, shard), "w") as tar:
        for index in rows:
            entry = cache.entries[index]
            data = serialize(cache.get(index))
            info = tarfile.TarInfo(f"{entry.key}.pt")
            info.size = len(data)
            # The data follows the header blocks addfile writes, pax ones included.
            offset = tar.offset + len(info.tobuf(tar.format, tar.encoding, tar.errors))
            tar.addfile(info, io.BytesIO(data))
            entries.append(replace(entry, loc=(shard, offset, len(data))))
    return entries


if __name__ == "__main__":
    import tempfile

    from rich import print

    from flow_control.fc2.data.cache.reader import SHARDS_DIR, open_cache
    from flow_control.fc2.data.cache.writer import CacheWriter

    generator = torch.Generator().manual_seed(0)
    with tempfile.TemporaryDirectory() as directory:
        random = CacheWriter(Path(directory, "random"))
        for i in range(11):
            # Equal costs with different shapes: the signature breaks the tie.
            width = int(torch.randint(1, 3, (1,), generator=generator))
            random.write(
                {
                    "key": f"row-{i:02d}" + "x" * 100 * (i == 3),  # a pax header
                    "cost": i % 3,
                    "latents": torch.randn(1, width, generator=generator),
                }
            )
        random.finish({})
        cache = open_cache(random.root)
        shards = plan_shards(cache.entries, 4, seed=5)
        assert shards == plan_shards(cache.entries, 4, seed=5)
        assert [len(rows) for rows in shards] == [4, 4, 3]
        assert sorted(i for rows in shards for i in rows) == list(range(11))
        for rows in shards:
            orders = [cache.entries[i].order for i in rows]
            assert orders == sorted(orders), orders

        position = {entry.key: i for i, entry in enumerate(cache.entries)}
        root = Path(directory, "packed")
        (root / SHARDS_DIR).mkdir(parents=True)
        for shard, rows in enumerate(shards):
            entries = write_shard(cache, shard, rows, root)
            with tarfile.open(shard_path(root, shard)) as tar:
                members = tar.getmembers()
                assert [m.name for m in members] == [f"{e.key}.pt" for e in entries]
                for member, entry in zip(members, entries, strict=True):
                    assert entry.loc == (shard, member.offset_data, member.size)
                    file = tar.extractfile(member)
                    assert file is not None
                    stored = torch.load(file, weights_only=True)
                    assert stored["key"] == entry.key
                    original = cache.get(position[entry.key])
                    assert torch.equal(stored["latents"], original["latents"])
        cache.close()
    print(
        f"[green]{len(shards)} shards in (cost, sig) order, loc at member data[/green]"
    )
