"""One run directory per job: `runs_root/experiment_name/run_id`."""

import json
import secrets
import time
from collections.abc import AsyncGenerator, Callable, Coroutine, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Any, Literal, Protocol, TextIO

from flow_control.fc2.runtime import Config, current

from .events import BaseSink, RunContext, Sink, SinkSpec, recording, sink_registry

_run: ContextVar[RunContext | None] = ContextVar("fc2_run", default=None)


def current_run() -> RunContext | None:
    """The run this entry program records into, if it declared one."""
    return _run.get()


class _MetricsFile(Sink):
    def __init__(self, directory: Path, rank: int) -> None:
        self.directory = directory
        self.rank = rank
        self._files: dict[bool, TextIO] = {}

    def _file(self, local: bool) -> TextIO:
        if local not in self._files:
            name = f"metrics-rank{self.rank}.jsonl" if local else "metrics.jsonl"
            self.directory.mkdir(parents=True, exist_ok=True)
            self._files[local] = (self.directory / name).open(
                "a", buffering=1, encoding="utf-8"
            )
        return self._files[local]

    def metrics(self, step: int, values: Mapping[str, float], local: bool) -> None:
        if not local and self.rank:
            return
        now = time.time()
        extra = {"rank": self.rank} if local else {}
        self._file(local).writelines(
            json.dumps({"t": now, "step": step, "key": key, "value": value, **extra})
            + "\n"
            for key, value in values.items()
        )

    async def close(self) -> None:
        for file in self._files.values():
            file.close()
        self._files.clear()


@sink_registry.register("jsonl")
class MetricsFile(BaseSink):
    """`metrics.jsonl` on the entry leader and a rank's own measurements in
    `metrics-rank<r>.jsonl`. One line per value: `t`, `step`, `key`, `value`."""

    type: Literal["jsonl"] = "jsonl"

    def open(self, run: RunContext, rank: int) -> Sink:
        return _MetricsFile(run.directory, rank)


class Run(Config):
    """The identity of a run and what it records."""

    experiment_name: str
    runs_root: Path = Path("runs")
    run_id: str | None = None
    """Names the run directory. Generated on the entry leader when unset."""
    sinks: tuple[SinkSpec, ...] = (MetricsFile(),)

    @asynccontextmanager
    async def open(self) -> AsyncGenerator[RunContext]:
        """Every entry enters once. The entries agree on the run, then each
        records its own events until it leaves."""
        entries = current().world.entries
        proposal = self.run_id
        if proposal is None and entries.rank == 0:
            proposal = f"{time.strftime('%Y%m%d%H%M%S')}-{secrets.token_hex(4)}"
        run_id = (await entries.gather("run", proposal))[0]
        context = RunContext(run_id, self.runs_root / self.experiment_name / run_id)
        if entries.rank == 0:
            context.directory.mkdir(parents=True, exist_ok=True)
        token = _run.set(context)
        try:
            sinks = [sink.open(context, entries.rank) for sink in self.sinks]
            async with recording(*sinks):
                yield context
        finally:
            _run.reset(token)


class _Observed(Protocol):
    @property
    def run(self) -> Run | None: ...


def observed[E: _Observed, T](
    main: Callable[[E], Coroutine[Any, Any, T]],
) -> Callable[[E], Coroutine[Any, Any, T]]:
    """Run an entry's `main` inside the run its `run` field declares."""

    @wraps(main)
    async def wrapper(entry: E) -> T:
        if entry.run is None:
            return await main(entry)
        async with entry.run.open():
            return await main(entry)

    return wrapper


if __name__ == "__main__":
    import tempfile

    from rich import print

    from flow_control.fc2.observability import events
    from flow_control.fc2.observability import run as package
    from flow_control.fc2.runtime import Entry, Runtime

    seen: list[int] = []

    class _Steps(events.Sink):
        async def step(self, step: int) -> None:
            seen.append(step)

    @events.sink_registry.register("_steps")
    class _StepSink(events.BaseSink):
        type: Literal["_steps"] = "_steps"

        def open(self, run: RunContext, rank: int) -> Sink:
            return _Steps()

    class _Check(Entry):
        type: Literal["observability-check"] = "observability-check"
        run: package.Run | None = None

        @package.observed
        async def main(self) -> str | None:
            await events.step(3)
            events.metrics(3, {"train/loss": 0.5})
            events.metrics(3, {"profile/seconds": 1.5}, local=True)
            context = package.current_run()
            return context.run_id if context else None

    events.metrics(0, {"ignored": 1.0})  # no run, no sink
    assert Runtime(device="cpu", entry=_Check()).run() is None and not seen
    with tempfile.TemporaryDirectory() as root:
        declared = package.Run.model_validate(
            {
                "experiment_name": "smoke",
                "runs_root": root,
                "sinks": [{"type": "jsonl"}, {"type": "_steps"}],
            }
        )
        run_id = Runtime(device="cpu", entry=_Check(run=declared)).run()
        directory = Path(root, "smoke", run_id)
        (line,) = (directory / "metrics.jsonl").read_text().splitlines()
        record = json.loads(line)
        assert (record["step"], record["key"], record["value"]) == (
            3,
            "train/loss",
            0.5,
        )
        (own,) = (directory / "metrics-rank0.jsonl").read_text().splitlines()
        assert json.loads(own)["rank"] == 0
        assert seen == [3] and package.current_run() is None
    print("[green]a declared run records global and per-rank metrics[/green]")
