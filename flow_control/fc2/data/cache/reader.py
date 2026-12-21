"""Synchronous random access to a published cache. Each get can run in its own I/O thread."""

import io
from pathlib import Path
from threading import Condition, RLock
from typing import Any
from weakref import finalize

import lmdb
import torch

from .index import INDEX_FILE, IndexEntry, read_entries, read_meta

SHARDS_DIR = "shards"

# LMDB allows one environment per path per process. Training and validation
# may read overlapping caches in different orders, with different row limits.
_environments: dict[str, tuple[lmdb.Environment, int]] = {}
_lock = RLock()


def _acquire(root: Path) -> lmdb.Environment:
    path = str(root.resolve())
    with _lock:
        if path in _environments:
            env, count = _environments[path]
        else:
            # A row spans many pages. Readahead fetches them in few requests:
            # cold 2 MB rows read about 9x faster on NFS than page by page.
            env, count = lmdb.open(path, readonly=True, lock=False), 0
        _environments[path] = env, count + 1
        return env


def _release(env: lmdb.Environment) -> None:
    with _lock:
        path = env.path()
        _, count = _environments[path]
        if count == 1:
            env.close()
            del _environments[path]
        else:
            _environments[path] = env, count - 1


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

        self._env: lmdb.Environment | None = None
        self._transactions = 0
        self._idle = Condition()
        if meta["format"] == "random" and meta["backend"] == "lmdb":
            self._env = _acquire(root)
            # Cancellation of to_thread(open_cache, ...) may leave a reader
            # that never reaches the source's finally clause.
            self._release = finalize(self, _release, self._env)

    def __len__(self) -> int:
        return len(self.entries)

    def get(self, index: int) -> dict[str, Any]:
        entry = self.entries[index]
        location = entry.loc
        source: Path | io.BytesIO
        if isinstance(location, tuple):
            shard, offset, size = location
            path = shard_path(self.root, shard)
            # A handle per get: threads never share a file position. Keeping
            # handles open saves about 0.5 ms per row on NFS, small beside a read.
            with path.open("rb") as file:
                file.seek(offset)
                data = file.read(size)
            if len(data) != size:
                raise OSError(
                    f"Short read of {entry.key!r} in {path} at {offset}: "
                    f"{len(data)} of {size} bytes"
                )
            source = io.BytesIO(data)
        elif self.meta.get("backend") == "lmdb":
            data = self._value(location)
            if data is None:
                raise KeyError(f"Missing LMDB key {location!r} in {self.root}")
            source = io.BytesIO(data)
        else:
            source = self.root / location

        row = torch.load(source, weights_only=True, map_location="cpu")
        if "__key__" in row:  # Early caches used this spelling.
            row.setdefault("key", row.pop("__key__"))
        return row

    def _value(self, key: str) -> bytes | None:
        # Transactions run concurrently. A get that a cancelled
        # asyncio.to_thread left running must finish before close() unmaps.
        with self._idle:
            env = self._env
            if env is None:
                raise lmdb.Error(f"LMDB reader for {self.root} is closed")
            self._transactions += 1
        try:
            with env.begin() as txn:
                return txn.get(key.encode())
        finally:
            with self._idle:
                self._transactions -= 1
                self._idle.notify_all()

    def close(self) -> None:
        with self._idle:
            if self._env is not None:
                self._env = None
                self._idle.wait_for(lambda: not self._transactions)
                self._release()


def open_cache(path: str | Path) -> CacheReader:
    root = Path(path)
    meta = read_meta(root)
    fmt, backend = meta.get("format"), meta.get("backend")
    if fmt != "packed" and not (fmt == "random" and backend in ("directory", "lmdb")):
        raise ValueError(
            f"Unsupported cache in {root} with format={fmt!r}, backend={backend!r}"
        )
    return CacheReader(root, meta)


if __name__ == "__main__":
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    from rich import print

    from flow_control.fc2.data.cache.writer import CacheWriter

    with tempfile.TemporaryDirectory() as directory:
        writer = CacheWriter(directory, backend="lmdb")
        for i in range(64):
            writer.write(
                {"key": f"k{i:02d}", "cost": 1, "x": torch.full((256, 256), i)}
            )
        writer.finish({})
        cache = open_cache(directory)
        # The validation view closes while the training view stays live.
        alias = Path(directory) / "alias"
        alias.symlink_to(directory, target_is_directory=True)
        preview = open_cache(alias)
        assert preview.get(3)["key"] == "k03"
        preview.close()
        preview.close()
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(cache.get, range(64)))
        assert [int(row["x"][-1, -1]) for row in rows] == list(range(64))
        # Closing while gets are in flight waits for their transactions; a
        # get after close raises instead of reading unmapped memory.
        with ThreadPoolExecutor(8) as pool:
            reads = [pool.submit(cache.get, i % 64) for i in range(2048)]
            cache.close()
        errors = [read.exception() for read in reads]
        assert all(e is None or isinstance(e, lmdb.Error) for e in errors), errors
        # The last close releases the path for a new independent environment.
        with lmdb.open(directory, readonly=True, lock=False):
            pass
        print(
            f"{errors.count(None)} gets before close, {len(errors) - errors.count(None)} after"
        )
    print("[green]LMDB gets run concurrently and close waits for them[/green]")
