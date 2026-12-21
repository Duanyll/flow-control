"""Per-rank windows of host-side counts, batch sizes and optional timings."""

import asyncio
import json
import time
from collections import Counter, defaultdict
from collections.abc import Generator, Iterable
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from queue import Full, Queue
from random import Random
from threading import Thread
from typing import NamedTuple

from pydantic import Field

from flow_control.utils.logging import get_logger

from .actors import Actor, Config


class Timing(Config):
    detail_sample_rate: float = Field(default=0.01, ge=0, le=1)
    """Fraction of individual row waits, host copies and RPCs timed."""


class Telemetry(Config):
    """Append per-rank windows to output_dir/rank<N>.jsonl, including workers."""

    output_dir: Path = Path("runs/telemetry")
    window_seconds: float = Field(default=15, gt=0, allow_inf_nan=False)
    timing: Timing | None = None
    """Enable host timings and named spans. Omit for counts and batch sizes."""


class Label(NamedTuple):
    kind: str
    actor: str = ""
    name: str = ""
    limit: int = 0
    variant: str = ""
    grad: bool = False


@dataclass
class Histogram:
    count: int = 0
    total: int = 0
    buckets: Counter[int] = field(default_factory=Counter)

    def add(self, value: int) -> None:
        self.count += 1
        self.total += value
        ceiling = value if value <= 64 else 1 << (value - 1).bit_length()
        self.buckets[ceiling] += 1


@dataclass
class Stats:
    counts: Counter[str] = field(default_factory=Counter)
    histograms: defaultdict[str, Histogram] = field(
        default_factory=lambda: defaultdict(Histogram)
    )

    def elapsed(self, name: str, seconds: float) -> None:
        self.histograms[name].add(round(seconds * 1e6))


class Window:
    """One owner per thread. Swap the whole table before the writer reads it."""

    def __init__(self, name: str, config: Telemetry) -> None:
        self.name = name
        self.timing = config.timing is not None
        self.rate = config.timing.detail_sample_rate if config.timing else 0.0
        # Keep sampling independent of application randomness.
        self.random = Random()
        self.stats: defaultdict[Label, Stats] = defaultdict(Stats)
        self.start = time.monotonic()

    def sample(self) -> bool:
        return self.rate > 0 and self.random.random() < self.rate

    def take(self, label: Label, rows: int, arrivals: Iterable[float] | None) -> Stats:
        stats = self.stats[label]
        if not rows:
            stats.counts["empty"] += 1
            return stats
        stats.histograms["rows"].add(rows)
        if rows == label.limit:
            stats.counts["full"] += 1
        elif label.kind == "batch":
            stats.counts["timeout"] += 1
        if arrivals is not None:
            now = time.monotonic()
            for i, when in enumerate(arrivals):
                if i == 0:
                    stats.elapsed("first_wait_us", now - when)
                if self.sample():
                    stats.elapsed("row_wait_us", now - when)
        return stats

    @contextmanager
    def call(self, label: Label, timed: bool) -> Generator[None]:
        start = time.monotonic() if timed else None
        outcome = "ok"
        try:
            yield
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except BaseException:
            outcome = "failed"
            raise
        finally:
            # The call may have outlived its starting window.
            stats = self.stats[label]
            stats.counts[outcome] += 1
            if start is not None:
                stats.elapsed("elapsed_us", time.monotonic() - start)


class _Snapshot(NamedTuple):
    thread: str
    end_unix_s: float
    duration_s: float
    final: bool
    device_age_s: float
    metrics: dict[Label, Stats]


class Recorder:
    """One writer and two independent tables, never shared for mutation."""

    def __init__(self, config: Telemetry, rank: int) -> None:
        self.config = config
        self.rank = rank
        self.loop = Window("loop", config)
        self.device = Window("device", config)
        self.rotate = False
        self.pending: Queue[_Snapshot | None] = Queue(maxsize=8)
        self.writer = Thread(target=self._write, name="fc2-telemetry")

    def _write(self) -> None:
        path = self.config.output_dir / f"rank{self.rank}.jsonl"
        failed = False
        while (snapshot := self.pending.get()) is not None:
            if failed:
                continue  # Keep draining so shutdown cannot block on a full queue.
            try:
                rows = [
                    label._asdict()
                    | {"counts": stats.counts, "histograms": stats.histograms}
                    for label, stats in snapshot.metrics.items()
                ]
                data = snapshot._asdict() | {"rank": self.rank, "metrics": rows}
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a") as output:
                    output.write(json.dumps(data, default=vars) + "\n")
            except Exception:
                failed = True
                get_logger(__name__).exception("Cannot write telemetry to %s", path)

    def flush(self, window: Window, final: bool = False) -> None:
        now = time.monotonic()
        snapshot = _Snapshot(
            window.name,
            time.time(),
            now - window.start,
            final,
            now - self.device.start,
            window.stats,
        )
        try:
            self.pending.put(snapshot, block=final)
        except Full:
            return  # Keep accumulating until the writer catches up.
        window.stats = defaultdict(Stats)
        window.start = now

    def schedule(self) -> None:
        def tick() -> None:
            self.flush(self.loop)
            self.rotate = True
            self.schedule()

        asyncio.get_running_loop().call_later(self.config.window_seconds, tick)

    @contextmanager
    def recording(self) -> Generator[None]:
        self.writer.start()
        token = active.set(self)
        try:
            yield
        finally:
            active.reset(token)
            self.flush(self.loop, final=True)
            self.flush(self.device, final=True)
            self.pending.put(None)
            self.writer.join()


active: ContextVar[Recorder | None] = ContextVar("fc2_telemetry", default=None)
_disabled = nullcontext()


def span(name: str, actor: str = "") -> AbstractContextManager[None]:
    """Time a named await on the loop. Use fixed names, never request data."""
    recorder = active.get()
    if recorder is None or not recorder.loop.timing:
        return _disabled
    return recorder.loop.call(Label("span", actor, name), True)


def detail(kind: str, actor: str = "", name: str = "") -> AbstractContextManager[None]:
    """Count every outcome, sample individual timings."""
    recorder = active.get()
    if recorder is None:
        return _disabled
    return recorder.loop.call(Label(kind, actor, name), recorder.loop.sample())


def observe_forward(
    actor: Actor,
    rows: int,
    *,
    variant: str = "",
    grad: bool = False,
    padding: int = 0,
    group_rows: int | None = None,
) -> None:
    """Record one model call on the device thread, after layout grouping."""
    recorder = active.get()
    if recorder is None:
        return
    stats = recorder.device.stats[
        Label("forward", actor.name, variant=variant, grad=grad)
    ]
    stats.histograms["rows"].add(rows)
    if group_rows is not None:
        stats.histograms["group_rows"].add(group_rows)
    if padding:
        stats.counts["padding"] += padding


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    from rich import print

    from flow_control.fc2 import runtime as rt

    class _Probe(Actor):
        @rt.op.batch(limit=2)
        def infer(self, key: str, items: list[int]) -> list[int]:
            rt.observe_forward(self, len(items))
            return items

    class _Check(rt.Entry):
        async def main(self) -> None:
            actor = rt.current().actors["probe"]
            assert isinstance(actor, _Probe)
            with rt.span("sample"):
                results = await asyncio.gather(
                    *(actor.infer("private", i) for i in range(3))
                )
                assert results == [0, 1, 2]

    with TemporaryDirectory() as directory:
        output = Path(directory)
        rt.Runtime(
            device="cpu",
            actors={"probe": _Probe()},
            entry=_Check(),
            batch_wait_seconds=0,
            telemetry=rt.Telemetry(output_dir=output, timing={"detail_sample_rate": 1}),
        ).run()
        report = (output / "rank0.jsonl").read_text()
        assert "private" not in report
        rows = [
            row for line in report.splitlines() for row in json.loads(line)["metrics"]
        ]
        batch = next(
            row for row in rows if row["kind"] == "batch" and row["histograms"]
        )
        assert batch["counts"] == {"full": 1, "timeout": 1}
        assert batch["histograms"]["row_wait_us"]["count"] == 3
        model = next(row for row in rows if row["kind"] == "forward")
        assert model["histograms"]["rows"]["buckets"] == {"1": 1, "2": 1}
        assert any(row["kind"] == "span" and row["name"] == "sample" for row in rows)
    print(
        "[green]telemetry counted one full batch, one timeout and two forwards[/green]"
    )
