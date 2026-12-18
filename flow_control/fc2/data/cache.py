"""FC2's synchronous I/O for the cache format in docs/data/formats.md."""

import hashlib
import io
import json
import re
from pathlib import Path
from threading import Lock
from typing import Any

import lmdb
import torch

KEY_PATTERN = re.compile(r"[A-Za-z0-9._-]+")


class CacheReader:
    """Retain only row locations. Each get can run in its own I/O thread."""

    def __init__(self, root: Path, meta: dict[str, Any]):
        self.root = root
        self.meta = meta
        with (root / "index.jsonl").open(encoding="utf-8") as index:
            self._locations: list[str | list[int]] = [
                json.loads(line)["loc"] for line in index if line.strip()
            ]
        if meta.get("rows", len(self)) != len(self):
            raise ValueError(
                f"{root} contains {len(self)} of {meta['rows']} indexed rows"
            )

        self._lock = Lock()
        self._env: lmdb.Environment | None = None
        if meta["format"] == "random" and meta["backend"] == "lmdb":
            self._env = lmdb.open(str(root), readonly=True, lock=False, readahead=False)

    def __len__(self) -> int:
        return len(self._locations)

    def get(self, index: int) -> dict[str, Any]:
        location = self._locations[index]
        source: Path | io.BytesIO
        if isinstance(location, list):
            shard, offset, size = location
            path = self.root / "shards" / f"{shard:06d}.tar"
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
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    fmt, backend = meta.get("format"), meta.get("backend")
    if fmt != "packed" and not (fmt == "random" and backend in ("directory", "lmdb")):
        raise ValueError(
            f"Unsupported cache in {root} with format={fmt!r}, backend={backend!r}"
        )
    return CacheReader(root, meta)


def _signature(row: dict[str, Any]) -> str:
    """Tie-break for rows with equal cost when packing a directory cache."""
    parts = []
    for name, value in sorted(row.items()):
        if isinstance(value, torch.Tensor):
            parts.append(f"{name}:{'x'.join(map(str, value.shape))}")
        elif isinstance(value, list):
            parts.append(f"{name}:[{len(value)}]")
    return ",".join(parts)


class CacheWriter:
    """One owner writes directory rows, publishing meta.json only on success."""

    def __init__(self, path: str | Path):
        self.root = Path(path)
        self.root.mkdir(parents=True, exist_ok=True)
        if any(self.root.iterdir()):
            raise FileExistsError(f"Cache output {self.root} is not empty")
        self._index = (self.root / "index.jsonl").open("x", encoding="utf-8")
        self._lines: dict[str, str] = {}
        self._prefixes: set[str] = set()

    def write(self, row: dict[str, Any]) -> None:
        if self._index.closed:
            raise ValueError("Cannot write to a closed cache")
        key = row["key"]
        if not isinstance(key, str) or not KEY_PATTERN.fullmatch(key):
            raise ValueError(
                f"Invalid cache key {key!r}, expected {KEY_PATTERN.pattern}"
            )
        if key in self._lines:
            raise ValueError(f"Duplicate cache key {key!r} in {self.root}")
        prefix = hashlib.sha1(key.encode()).hexdigest()[:2]
        loc = f"rows/{prefix}/{key}.pt"
        image_size = row.get("image_size")
        entry = {
            "key": key,
            "cost": int(row["cost"]),
            "sig": _signature(row),
            "image_size": [int(d) for d in image_size] if image_size else None,
            "loc": loc,
        }
        path = self.root / loc
        if prefix not in self._prefixes:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._prefixes.add(prefix)
        torch.save(row, path)
        self._lines[key] = json.dumps(entry) + "\n"

    def finish(self, metadata: dict[str, Any]) -> None:
        self._index.writelines(self._lines[key] for key in sorted(self._lines))
        self.close()
        meta = {
            **metadata,
            "format": "random",
            "backend": "directory",
            "version": 1,
            "rows": len(self._lines),
        }
        pending = self.root / "meta.json.tmp"
        pending.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        pending.replace(self.root / "meta.json")

    def close(self) -> None:
        self._index.close()
