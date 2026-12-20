"""`index.jsonl` and `meta.json`: what a plan may know about a row without reading it."""

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

INDEX_FILE = "index.jsonl"
META_FILE = "meta.json"
VERSION = 1
KEY_PATTERN = re.compile(r"[A-Za-z0-9._-]+")

type Location = str | tuple[int, int, int]
"""Directory: path under the cache root. LMDB: the key. Packed: shard, byte
offset of the member data, byte size."""


def signature(row: Mapping[str, Any]) -> str:
    """Tie-break for rows of equal cost: every top-level tensor shape and
    sequence length, sorted by name. `image_size` has its own index field."""
    parts = []
    for name, value in sorted(row.items()):
        if isinstance(value, torch.Tensor):
            parts.append(f"{name}:{'x'.join(map(str, value.shape))}")
        elif isinstance(value, list | tuple) and name != "image_size":
            parts.append(f"{name}:[{len(value)}]")
    return ",".join(parts)


@dataclass(frozen=True, slots=True)
class IndexEntry:
    key: str
    cost: int
    sig: str
    image_size: tuple[int, int] | None
    loc: Location

    @classmethod
    def of(cls, row: Mapping[str, Any], loc: Location) -> "IndexEntry":
        """The entry of a prepared row about to be stored at `loc`."""
        key = row["key"]
        if not isinstance(key, str) or not KEY_PATTERN.fullmatch(key):
            raise ValueError(
                f"Invalid cache key {key!r}, expected {KEY_PATTERN.pattern}"
            )
        if "cost" not in row:
            raise KeyError(
                f"Row {key!r} has no cost. A cache holds rows a processor prepared."
            )
        size = row.get("image_size")
        return cls(
            key,
            int(row["cost"]),
            signature(row),
            (int(size[0]), int(size[1])) if size else None,
            loc,
        )

    @property
    def order(self) -> tuple[int, str]:
        """The sort key of every cost-aware plan."""
        return self.cost, self.sig

    def to_json(self) -> str:
        return json.dumps(
            {
                "key": self.key,
                "cost": self.cost,
                "sig": self.sig,
                "image_size": list(self.image_size) if self.image_size else None,
                "loc": list(self.loc) if isinstance(self.loc, tuple) else self.loc,
            },
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, line: str) -> "IndexEntry":
        entry = json.loads(line)
        size, loc = entry["image_size"], entry["loc"]
        return cls(
            entry["key"],
            int(entry["cost"]),
            entry["sig"],
            (int(size[0]), int(size[1])) if size else None,
            (int(loc[0]), int(loc[1]), int(loc[2])) if isinstance(loc, list) else loc,
        )


def read_entries(path: Path) -> list[IndexEntry]:
    """One index file: the published `index.jsonl` or a writer's part."""
    with path.open(encoding="utf-8") as lines:
        return [IndexEntry.from_json(line) for line in lines if line.strip()]


def read_meta(root: Path) -> dict[str, Any]:
    path = root / META_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"{root} has no {META_FILE}. A writer publishes it last, so this is "
            "not a cache or its writer did not finish."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def publish(root: Path, entries: Iterable[IndexEntry], meta: Mapping[str, Any]) -> None:
    """Write `index.jsonl` in the given order, then `meta.json` atomically.

    A reader accepts the directory only after the last step.
    """
    entries = list(entries)
    with (root / INDEX_FILE).open("w", encoding="utf-8") as index:
        index.writelines(entry.to_json() + "\n" for entry in entries)
    pending = root / (META_FILE + ".tmp")
    pending.write_text(
        json.dumps(
            {**meta, "version": VERSION, "rows": len(entries)},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    pending.replace(root / META_FILE)


if __name__ == "__main__":
    import tempfile

    from rich import print

    row = {
        "key": "a",
        "cost": 3,
        "image_size": (32, 32),
        "prompt_embeds": torch.zeros(1, 4, 8),
        "clean_latents": torch.zeros(2, 16, 64),
        "reference_latents": (torch.zeros(1, 4, 64),) * 3,
    }
    entry = IndexEntry.of(row, "rows/aa/a.pt")
    assert (
        entry.sig == "clean_latents:2x16x64,prompt_embeds:1x4x8,reference_latents:[3]"
    )
    packed = IndexEntry("b", 1, "", None, (0, 512, 1024))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        publish(root, [entry, packed], {"format": "random", "backend": "directory"})
        assert read_entries(root / INDEX_FILE) == [entry, packed]
        assert read_meta(root) == {
            "format": "random",
            "backend": "directory",
            "version": 1,
            "rows": 2,
        }
    for bad in ({"key": "no spaces", "cost": 1}, {"key": "ok"}):
        try:
            IndexEntry.of(bad, "x")
        except (ValueError, KeyError) as error:
            print("rejected:", error)
        else:
            raise AssertionError(bad)
    print("[green]index entries round trip and publish meta.json last[/green]")
