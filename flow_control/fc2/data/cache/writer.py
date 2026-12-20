"""Write a random cache. Every writer owns one part; the leader merges them."""

import hashlib
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Protocol

import torch
from torch import Tensor

from flow_control.fc2.runtime import Config, Row, host

from .index import IndexEntry, Location, publish, read_entries


async def payload(value: Any) -> Any:
    """What a cache stores of a row value: plain CPU values, nested conditions
    included."""
    if isinstance(value, Tensor):
        tensor = await host(value)
        # torch.save serializes the entire storage backing a view. CPU-only
        # actors can return slices of the same microbatch.
        if tensor.untyped_storage().nbytes() > tensor.nbytes:
            return tensor.clone()
        return tensor
    if isinstance(value, Row):
        return {k: await payload(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple([await payload(v) for v in value])
    return value


class Backend(Protocol):
    """Where the payload of one row goes. One instance per writer."""

    def put(self, key: str, row: dict[str, Any]) -> Location: ...
    def close(self) -> None: ...


class DirectoryBackend:
    """`rows/<hh>/<key>.pt`, 256 sub-directories by key hash."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._made: set[str] = set()

    def put(self, key: str, row: dict[str, Any]) -> Location:
        prefix = hashlib.sha1(key.encode()).hexdigest()[:2]
        loc = f"rows/{prefix}/{key}.pt"
        path = self.root / loc
        if prefix not in self._made:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._made.add(prefix)
        torch.save(row, path)
        return loc

    def close(self) -> None: ...


BACKENDS = {"directory": DirectoryBackend}
"""Constructors by `meta.json` backend name, each taking the cache root."""


class CacheWriter:
    """One owner writes rows and, on close, the index part that lists them.

    Nothing is a cache until `merge` publishes `meta.json`.
    """

    def __init__(self, path: str | Path, part: int = 0, backend: str = "directory"):
        self.root = Path(path)
        self.root.mkdir(parents=True, exist_ok=True)
        self.part = part
        self.backend = backend
        self._store: Backend | None = BACKENDS[backend](self.root)
        self._entries: dict[str, IndexEntry] = {}

    def write(self, row: dict[str, Any]) -> None:
        if self._store is None:
            raise ValueError("Cannot write to a closed cache")
        entry = IndexEntry.of(row, "")
        if entry.key in self._entries:
            raise ValueError(f"Duplicate cache key {entry.key!r} in {self.root}")
        loc = self._store.put(entry.key, row)
        self._entries[entry.key] = IndexEntry(
            entry.key, entry.cost, entry.sig, entry.image_size, loc
        )

    def close(self) -> None:
        """Release the backend and leave this writer's index part for `merge`."""
        if self._store is None:
            return
        self._store.close()
        self._store = None
        part = self.root / f"index-{self.part}.jsonl"
        part.write_text(
            "".join(entry.to_json() + "\n" for entry in self._entries.values()),
            encoding="utf-8",
        )

    def finish(self, metadata: Mapping[str, Any]) -> None:
        """Close and publish: the whole job of a cache with a single writer."""
        self.close()
        merge(self.root, {**metadata, "backend": self.backend})


def merge(root: Path, metadata: Mapping[str, Any]) -> list[IndexEntry]:
    """Leader step after every writer closed: publish the parts as one cache.

    Entries are sorted by key. `metadata` carries `backend`.
    """
    parts = sorted(root.glob("index-*.jsonl"))
    entries = sorted(
        (entry for part in parts for entry in read_entries(part)),
        key=lambda entry: entry.key,
    )
    duplicates = sorted(
        {a.key for a, b in zip(entries, entries[1:], strict=False) if a.key == b.key}
    )
    if duplicates:
        raise ValueError(
            f"{len(duplicates)} duplicate keys in {root}, such as {duplicates[:5]}. "
            "Keys must be unique within a cache."
        )
    publish(root, entries, {**metadata, "format": "random"})
    for part in parts:
        part.unlink()
    return entries


class CacheOutput(Config):
    """The cache an entry writes."""

    path: Path
    backend: Literal["directory"] = "directory"
    overwrite: bool = False
    """Replace a non-empty output directory instead of refusing it."""

    def prepare(self) -> None:
        """Leader only, before any writer opens: make `path` an empty directory."""
        if self.path.is_dir() and any(self.path.iterdir()):
            if not self.overwrite:
                raise FileExistsError(
                    f"Cache output {self.path} is not empty. Set overwrite to replace it."
                )
            shutil.rmtree(self.path)
        self.path.mkdir(parents=True, exist_ok=True)

    def writer(self, part: int = 0) -> CacheWriter:
        return CacheWriter(self.path, part, self.backend)

    def publish(self, metadata: Mapping[str, Any]) -> list[IndexEntry]:
        return merge(self.path, {**metadata, "backend": self.backend})


if __name__ == "__main__":
    import tempfile

    from rich import print

    from flow_control.fc2.data.cache.reader import open_cache

    def row(key: str, cost: int) -> dict[str, Any]:
        return {"key": key, "cost": cost, "image_size": (8, 8), "x": torch.ones(1, 2)}

    with tempfile.TemporaryDirectory() as directory:
        output = CacheOutput(path=Path(directory, "cache"))
        output.prepare()
        # Two owners, as two entry ranks would write, then one leader merge.
        writers = [output.writer(part) for part in range(2)]
        for i, key in enumerate(["d", "a", "c", "b"]):
            writers[i % 2].write(row(key, 10 - i))
        assert not (output.path / "meta.json").exists()
        for writer in writers:
            writer.close()
        entries = output.publish({"mode": "training"})
        assert [entry.key for entry in entries] == ["a", "b", "c", "d"]
        assert not list(output.path.glob("index-*.jsonl"))
        cache = open_cache(output.path)
        assert cache.meta["mode"] == "training" and cache.meta["rows"] == 4
        assert [cache.get(i)["key"] for i in range(4)] == ["a", "b", "c", "d"]
        assert [entry.cost for entry in cache.entries] == [9, 7, 8, 10]
        try:
            output.prepare()
        except FileExistsError as error:
            print("rejected:", error)
        else:
            raise AssertionError("a published cache must not be overwritten silently")

        # The same key from two owners is found at the merge.
        clash = CacheOutput(path=Path(directory, "clash"))
        for part in range(2):
            writer = clash.writer(part)
            writer.write(row("same", 1))
            writer.close()
        try:
            clash.publish({})
        except ValueError as error:
            print("rejected:", error)
        else:
            raise AssertionError("duplicate keys across parts must be rejected")
        assert not (clash.path / "meta.json").exists()
    print("[green]parts merge into one cache; meta.json marks it complete[/green]")
