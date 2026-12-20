"""Synchronous random access to a published cache. Each get can run in its own I/O thread."""

import io
from pathlib import Path
from threading import Lock
from typing import Any

import lmdb
import torch

from .index import INDEX_FILE, IndexEntry, read_entries, read_meta

SHARDS_DIR = "shards"


def shard_path(root: Path, shard: int) -> Path:
    return root / SHARDS_DIR / f"{shard:06d}.tar"


class CacheReader:
    """Rows by position in `index.jsonl`. `entries` is the planning metadata."""

    def __init__(self, root: Path, meta: dict[str, Any]):
        self.root = root
        self.meta = meta
        self.entries: list[IndexEntry] = read_entries(root / INDEX_FILE)
        if meta.get("rows", len(self)) != len(self):
            raise ValueError(
                f"{root} contains {len(self)} of {meta['rows']} indexed rows"
            )

        self._lock = Lock()
        self._env: lmdb.Environment | None = None
        if meta["format"] == "random" and meta["backend"] == "lmdb":
            self._env = lmdb.open(str(root), readonly=True, lock=False, readahead=False)

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, index: int) -> dict[str, Any]:
        location = self.entries[index].loc
        source: Path | io.BytesIO
        if isinstance(location, tuple):
            shard, offset, size = location
            path = shard_path(self.root, shard)
            with path.open("rb") as file:
                file.seek(offset)
                data = file.read(size)
            if len(data) != size:
                raise OSError(
                    f"Short read in {path} at {offset}, expected {size} bytes"
                )
            source = io.BytesIO(data)
        elif self._env is not None:
            # Cancellation of asyncio.to_thread can race close() with a transaction.
            with self._lock, self._env.begin() as txn:
                data = txn.get(location.encode())
            if data is None:
                raise KeyError(f"Missing LMDB key {location!r} in {self.root}")
            source = io.BytesIO(data)
        else:
            source = self.root / location

        row = torch.load(source, weights_only=True, map_location="cpu")
        if "__key__" in row:  # Early caches used this spelling.
            row.setdefault("key", row.pop("__key__"))
        return row

    def close(self) -> None:
        if self._env is not None:
            with self._lock:
                self._env.close()


def open_cache(path: str | Path) -> CacheReader:
    root = Path(path)
    meta = read_meta(root)
    fmt, backend = meta.get("format"), meta.get("backend")
    if fmt != "packed" and not (fmt == "random" and backend in ("directory", "lmdb")):
        raise ValueError(
            f"Unsupported cache in {root} with format={fmt!r}, backend={backend!r}"
        )
    return CacheReader(root, meta)
