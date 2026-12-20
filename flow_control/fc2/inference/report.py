"""Where finished samples go: previews, per-sample metrics and record caches.

    <root>/
      meta.json                the caller's description, `rows` and `ranks`
      metrics.jsonl            one line per sample, the leader's lines first
      <variant>/<index>.png    `previews`
      records/<variant>/       `records`: a directory cache of the result rows

Until `finish`, each entry rank owns `metrics-<rank>.jsonl` and its part of
every record cache.
"""

import asyncio
import json
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote

from pydantic import BeforeValidator
from torch import Tensor

from flow_control.fc2.data.cache.index import KEY_PATTERN, META_FILE
from flow_control.fc2.data.cache.writer import CacheOutput, CacheWriter, payload
from flow_control.fc2.observability import events
from flow_control.fc2.runtime import Config, Row, current, host
from flow_control.utils.logging import get_logger
from flow_control.utils.tensor import tensor_to_pil

logger = get_logger(__name__)

METRICS_FILE = "metrics.jsonl"
RECORDS_DIR = "records"

type _Preview = tuple[str, int, str, str, str | None]
"""Variant, index, key, path under the root and caption of a saved preview."""


def _plain(value: Any) -> Any:
    """A host value as JSON: a one-element tensor is a number, another a list."""
    if isinstance(value, Tensor):
        return value.item() if value.numel() == 1 else value.tolist()
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return value


def _flatten(metrics: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """`{"reward_raw": {"a": x}}` becomes `{"reward_raw.a": x}`."""
    flat: dict[str, Any] = {}
    for name, value in metrics.items():
        if isinstance(value, Mapping):
            flat.update(_flatten(value, f"{prefix}{name}."))
        else:
            flat[f"{prefix}{name}"] = _plain(value)
    return flat


def _part(root: Path, rank: int) -> Path:
    return root / f"metrics-{rank}.jsonl"


def _clear(root: Path) -> None:
    """Remove the parts an earlier run left, such as a failed one with more
    ranks, before any rank opens its own. The merge would take them for this
    run's."""
    stale = [
        *root.glob("metrics-*.jsonl"),
        *root.glob(f"{RECORDS_DIR}/*/index-*.jsonl"),
    ]
    for part in stale:
        part.unlink()
    if stale:
        logger.warning(
            "Removed %d part files of an earlier run under %s", len(stale), root
        )


def _start(root: Path, rank: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    _part(root, rank).write_text("", encoding="utf-8")


class Report(Config):
    """The output directory of a generation job and what it holds."""

    path: Path
    previews: bool = True
    """Save `<variant>/<index>.png` for every sample."""
    records: bool = False
    """Also store every result row under `records/<variant>/`, which
    `{"type": "cache", "path": "<path>/records/<variant>"}` opens."""

    async def open(self, root: Path | None = None, step: int = 0) -> "ReportWriter":
        """This rank's writer. Every entry awaits this, also one that will
        write nothing.

        `root` replaces `path`, as for one validation step. `step` labels the
        previews the leader reports from it.
        """
        entries = current().world.entries
        writer = ReportWriter(self, self.path if root is None else root, step)
        if entries.rank == 0:
            await writer._run(_clear, writer.root)
        await entries.barrier()
        await writer._run(_start, writer.root, writer.rank)
        return writer


def _path(value: object) -> object:
    return {"path": value} if isinstance(value, str | Path) else value


ReportPath = Annotated[
    Report, BeforeValidator(_path, json_schema_input_type=str | Report)
]
"""A report, or just its directory."""


class ReportWriter:
    """One per entry rank and output root, from `Report.open`. Ranks never
    write the same file."""

    def __init__(self, report: Report, root: Path, step: int) -> None:
        entries = current().world.entries
        self.report = report
        self.root = root
        self.step = step
        self.rank = entries.rank
        self.ranks = entries.size
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._records: dict[str, CacheWriter] = {}

    async def _run[T](self, work: Callable[..., T], *args: Any) -> T:
        """File work of this writer, all of it on one thread. Draws write
        concurrently, a cache writer is not thread-safe, and a write whose
        caller was cancelled keeps running: nothing may overlap it."""
        return await asyncio.get_running_loop().run_in_executor(self._pool, work, *args)

    def _cache(self, variant: str) -> CacheOutput:
        # Every row is drawn once per variant, so a variant is a cache of its own.
        return CacheOutput(path=self.root / RECORDS_DIR / quote(variant, safe=""))

    async def write(
        self,
        index: int,
        variant: str,
        row: Row,
        preview: Tensor | None,
        metrics: Mapping[str, Any],
        *,
        caption: str | None = None,
    ) -> None:
        """One finished sample of this rank.

        `row` is what a record keeps. It carries `key` and, for a record,
        `cost`. `preview` is the image to show for it and `caption` its text.
        `metrics` are its scores: nested mappings are flattened with `.`.
        """
        key = row["key"]
        record = None
        if self.report.records:
            if not isinstance(key, str) or not KEY_PATTERN.fullmatch(key):
                # Raw sources take keys from file names or a key column. Refuse
                # before anything of this row is written.
                raise ValueError(
                    f"Row key {key!r} cannot name a record file "
                    f"({KEY_PATTERN.pattern}). Rename the source rows (the files "
                    "of a directory source, the key column otherwise) or turn "
                    "output.records off."
                )
            record = await payload(row)
        line = {
            "key": key,
            "index": index,
            "variant": variant,
            "rank": self.rank,
            "image_size": _plain(row.get("image_size")),
            "cost": row.get("cost"),
            **_flatten(await payload(Row(metrics))),
        }
        pixels = None
        if self.report.previews and preview is not None:
            pixels = await host(preview)
        await self._run(self._persist, index, variant, line, pixels, record, caption)

    def _persist(
        self,
        index: int,
        variant: str,
        line: dict[str, Any],
        pixels: Tensor | None,
        record: dict[str, Any] | None,
        caption: str | None,
    ) -> None:
        if record is not None:
            if variant not in self._records:
                self._records[variant] = self._cache(variant).writer(self.rank)
            self._records[variant].write(record)
        preview = None
        if pixels is not None:
            preview = f"{quote(variant, safe='')}/{index:06d}.png"
            path = self.root / preview
            path.parent.mkdir(parents=True, exist_ok=True)
            tensor_to_pil(pixels).save(path)
        # Last, and closed again: a line in the part is a sample whose files
        # are complete, also after a failure.
        sample = {"sample": line, "preview": preview, "caption": caption}
        with _part(self.root, self.rank).open("a", encoding="utf-8") as part:
            part.write(json.dumps(sample, ensure_ascii=False) + "\n")

    async def finish(
        self, meta: Mapping[str, Any] | None = None, *, artifacts: int | None = None
    ) -> None:
        """Every entry calls this once, after its last `write`.

        The leader merges what every rank wrote, describes the report with
        `meta` and reports the previews of all ranks in (variant, index)
        order, only the first `artifacts` of them when given.
        """
        await self._run(self._close)
        await current().world.entries.barrier()
        previews = await self._run(self._merge, meta or {}) if self.rank == 0 else []
        self._pool.shutdown(wait=False)
        for variant, _, key, path, caption in previews[:artifacts]:
            events.artifact(
                self.step, f"{variant}/{key}", self.root / path, caption=caption
            )

    def _close(self) -> None:
        for records in self._records.values():
            records.close()

    def _samples(self) -> Iterator[dict[str, Any]]:
        for rank in range(self.ranks):
            with _part(self.root, rank).open(encoding="utf-8") as part:
                yield from map(json.loads, part)

    def _merge(self, meta: Mapping[str, Any]) -> list[_Preview]:
        """Leader, after every rank closed its parts."""
        previews: list[_Preview] = []
        variants: set[str] = set()
        rows = 0
        with (self.root / METRICS_FILE).open("w", encoding="utf-8") as merged:
            for sample in self._samples():
                line = sample["sample"]
                merged.write(json.dumps(line, ensure_ascii=False) + "\n")
                rows += 1
                variant, index, key = line["variant"], line["index"], line["key"]
                variants.add(variant)
                if sample["preview"] is not None:
                    previews.append(
                        (variant, index, key, sample["preview"], sample["caption"])
                    )
        if self.report.records:
            for variant in sorted(variants):
                self._cache(variant).publish({})
        description = {**meta, "rows": rows, "ranks": self.ranks}
        (self.root / META_FILE).write_text(
            json.dumps(description, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        for rank in range(self.ranks):
            _part(self.root, rank).unlink()
        logger.info("Report at %s: %d rows from %d ranks", self.root, rows, self.ranks)
        return sorted(previews, key=lambda preview: preview[:2])


if __name__ == "__main__":
    import tempfile
    from typing import Literal

    import torch
    from rich import print

    from flow_control.fc2.data.cache.reader import open_cache

    # Run as a script, this file is a second copy of the module the package
    # imports. Take the classes from the package path.
    from flow_control.fc2.inference import report as package
    from flow_control.fc2.runtime import Entry, Runtime

    type _Seen = tuple[int, str, Path, str | None]

    class _Artifacts(events.Sink):
        def __init__(self) -> None:
            self.seen: list[_Seen] = []

        def artifact(
            self, step: int, name: str, path: Path, caption: str | None
        ) -> None:
            self.seen.append((step, name, path, caption))

    def image(index: int) -> Tensor:
        return torch.rand(1, 3, 8, 8, generator=torch.Generator().manual_seed(index))

    class _Check(Entry):
        type: Literal["report-check"] = "report-check"
        output: package.ReportPath

        async def main(self) -> list[_Seen]:
            sink = _Artifacts()
            async with events.recording(sink):
                writer = await self.output.open(step=7)
                for index in range(3):
                    row = Row(
                        key=f"k{index}",
                        cost=3 + index,
                        image_size=(8, 8),
                        clean_image=image(index),
                    )
                    metrics = {
                        "reward": torch.tensor([0.5 * index]),
                        "reward_raw": {"a": index, "b": torch.arange(3) * index},
                    }
                    for variant in ("ema", "base"):
                        await writer.write(
                            index,
                            variant,
                            row,
                            row["clean_image"],
                            metrics,
                            caption=f"prompt {index}",
                        )
                try:
                    await writer.write(3, "ema", Row(key="no spaces", cost=1), None, {})
                except ValueError as error:
                    print("rejected:", error)
                else:
                    raise AssertionError("invalid key accepted")
                await writer.finish({"note": "smoke"}, artifacts=4)
            return sink.seen

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory, "report")
        # A failed run with more ranks closed its parts and never merged them.
        stale = [_part(root, 3), root / RECORDS_DIR / "ema" / "index-3.jsonl"]
        for part in stale:
            part.parent.mkdir(parents=True, exist_ok=True)
            part.write_text('{"sample": {"key": "stale"}}\n')
        output = package.Report(path=root, records=True)
        seen = Runtime(device="cpu", entry=_Check(output=output)).run()

        lines = [
            json.loads(line) for line in (root / METRICS_FILE).read_text().splitlines()
        ]
        assert [(line["key"], line["variant"]) for line in lines] == [
            (f"k{index}", variant) for index in range(3) for variant in ("ema", "base")
        ], lines
        assert lines[2] == {
            "key": "k1", "index": 1, "variant": "ema", "rank": 0,
            "image_size": [8, 8], "cost": 4,
            "reward": 0.5, "reward_raw.a": 1, "reward_raw.b": [0, 1, 2],
        }  # fmt: skip
        assert json.loads((root / META_FILE).read_text()) == {
            "note": "smoke",
            "rows": 6,
            "ranks": 1,
        }
        assert sorted(str(p.relative_to(root)) for p in root.rglob("*.png")) == [
            f"{variant}/{index:06d}.png"
            for variant in ("base", "ema")
            for index in range(3)
        ]
        for variant in ("base", "ema"):
            records = open_cache(root / RECORDS_DIR / variant)
            assert [entry.key for entry in records.entries] == ["k0", "k1", "k2"]
            assert [entry.cost for entry in records.entries] == [3, 4, 5]
            assert torch.equal(records.get(2)["clean_image"], image(2))
        # Previews of every variant in (variant, index) order, the first four.
        assert seen == [
            (7, f"{variant}/k{index}", root / variant / f"{index:06d}.png", caption)
            for variant, index, caption in [
                ("base", 0, "prompt 0"),
                ("base", 1, "prompt 1"),
                ("base", 2, "prompt 2"),
                ("ema", 0, "prompt 0"),
            ]
        ], seen
        assert not list(root.glob("metrics-*.jsonl"))
        assert not list(root.glob(f"{RECORDS_DIR}/*/index-*.jsonl"))
    print("[green]a report merges metrics, records and previews of its run[/green]")
