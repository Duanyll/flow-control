"""One run directory per run: `runs_root/experiment_name/run_id`.

A run spans every launch that continues it. On each launch the entry leader
rewrites `meta.json` (the job's config) and points `logs` at this launch's
rank logs. The `jsonl` sink appends global metrics to `metrics.jsonl`. Every
entry appends its own measurements to `metrics-rank<r>.jsonl`, each line
tagged with the launch's `attempt_id`; when the entries leave, the leader
folds this launch's lines into one mean per step and key and hands them to the
sinks as global metrics.
"""

import asyncio
import json
import os
import re
import secrets
import socket
import time
from collections import defaultdict
from collections.abc import AsyncGenerator, Callable, Coroutine, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Any, Literal, Protocol, TextIO

from flow_control.fc2.checkpoints.manifest import snapshots
from flow_control.fc2.runtime import Config, current
from flow_control.utils.logging import LOG_DIR, get_logger, get_version

from .events import BaseSink, RunContext, Sink, SinkSpec, recording, sink_registry

logger = get_logger(__name__)

AUTO = "$auto"
"""The checkpoint path `checkpoints` in the directory of the entry's run."""

_GENERATED = re.compile(r"^\d{14}-[0-9a-f]{8}$")

_run: ContextVar[RunContext | None] = ContextVar("fc2_run", default=None)


def current_run() -> RunContext | None:
    """The run this entry program records into, if it declared one."""
    return _run.get()


def _attempt_id() -> str:
    """`slurm-<job>[_<array>]` or `local-<time>-<pid>`, then a random suffix:
    a requeued job keeps its Slurm id, and so do the launches of one allocation."""
    job = os.getenv("SLURM_JOB_ID")
    if job:
        array = os.getenv("SLURM_ARRAY_TASK_ID")
        where = f"slurm-{job}_{array}" if array else f"slurm-{job}"
    else:
        where = f"local-{time.strftime('%Y%m%d%H%M%S')}-{os.getpid()}"
    return f"{where}-{secrets.token_hex(4)}"


def _resumable(experiment: Path) -> str | None:
    """The newest generated run of `experiment` with a committed snapshot that
    a resume picks (a final one is not). Blocking."""
    runs = sorted(
        directory.name
        for directory in (experiment.iterdir() if experiment.is_dir() else ())
        if _GENERATED.match(directory.name)
        and any(s.tier != "final" for s in snapshots(directory / "checkpoints"))
    )
    return runs[-1] if runs else None


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.resolve(strict=False) == right.resolve(strict=False)
    except OSError:
        return False


def _link_logs(link: Path) -> None:
    """Point `link` at this launch's `LOG_DIR`. Blocking."""
    target = LOG_DIR.resolve(strict=False)
    if link.is_symlink():
        if _same_path(link, target):
            return
        link.unlink()
    elif link.exists():
        if not _same_path(link, target):
            logger.warning(
                "Run log link target %s already exists and is not a symlink; "
                "leaving it unchanged.",
                link,
            )
        return
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        logger.exception("Failed to create run log symlink %s -> %s", link, target)


def _begin(run: RunContext, config: dict[str, Any]) -> None:
    """The leader opens a launch of `run`: its directory, `meta.json` and the
    logs link. Blocking."""
    run.directory.mkdir(parents=True, exist_ok=True)
    meta = {
        **config,
        "run_id": run.run_id,
        "attempt_id": run.attempt_id,
        "flow_control_version": get_version(),
    }
    (run.directory / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _link_logs(run.directory / "logs")
    started: dict[str, Any] = {
        "training_type": config["entry"]["type"],
        "attempt_id": run.attempt_id,
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
    }
    if job := os.getenv("SLURM_JOB_ID"):
        started["slurm_job_id"] = job
        if array := os.getenv("SLURM_ARRAY_TASK_ID"):
            started["slurm_array_task_id"] = array
    logger.info("Run %s attempt %s at %s", run.run_id, run.attempt_id, run.directory)
    logger.info("Run started: %s", started)


def _rank_file(directory: Path, rank: int) -> Path:
    return directory / f"metrics-rank{rank}.jsonl"


def _fold(directory: Path, ranks: int, attempt: str) -> dict[int, dict[str, float]]:
    """The mean of each step and key over the per-rank lines of `attempt`,
    steps ascending. Blocking."""
    values: defaultdict[int, defaultdict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for rank in range(ranks):
        path = _rank_file(directory, rank)
        if not path.is_file():
            continue
        torn = 0
        with path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    torn += 1  # a launch that died mid-line
                    continue
                if record.get("attempt_id") == attempt:
                    values[record["step"]][record["key"]].append(record["value"])
        if torn:
            logger.warning("Skipped %d unreadable lines in %s", torn, path)
    return {
        step: {key: sum(v) / len(v) for key, v in keys.items()}
        for step, keys in sorted(values.items())
    }


class _Lines(Sink):
    """Appends a line per value, `t`, `step`, `key`, `value` and `fields`, of
    the global metrics or of this rank's own."""

    def __init__(self, path: Path, *, local: bool, **fields: Any) -> None:
        self.path = path
        self.local = local
        self.fields = fields
        self._file: TextIO | None = None

    def metrics(self, step: int, values: Mapping[str, float], local: bool) -> None:
        if local != self.local:
            return
        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("a", buffering=1, encoding="utf-8")
        now = time.time()
        self._file.writelines(
            json.dumps(
                {"t": now, "step": step, "key": key, "value": value, **self.fields},
                ensure_ascii=False,
            )
            + "\n"
            for key, value in values.items()
        )

    async def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


@sink_registry.register("jsonl")
class MetricsFile(BaseSink):
    """`metrics.jsonl` on the entry leader, appended by every launch of the
    run. One line per global value: `t`, `step`, `key`, `value`."""

    type: Literal["jsonl"] = "jsonl"

    def open(self, run: RunContext, rank: int) -> Sink:
        if rank:
            return Sink()
        return _Lines(run.directory / "metrics.jsonl", local=False)


class Run(Config):
    """The identity of a run and what it records."""

    experiment_name: str
    runs_root: Path = Path("runs")
    run_id: str | None = None
    """Names the run directory. Unset, the entry leader continues the newest
    generated run of the experiment that holds a committed snapshot when the
    entry's checkpoint has path `$auto` and `resume: true`, and otherwise
    generates a new id."""
    sinks: tuple[SinkSpec, ...] = (MetricsFile(),)

    def _choose(self, resume: bool) -> str:
        if self.run_id is not None:
            return self.run_id
        if resume and (found := _resumable(self.runs_root / self.experiment_name)):
            logger.info("Continuing run %s, which holds a committed snapshot", found)
            return found
        return f"{time.strftime('%Y%m%d%H%M%S')}-{secrets.token_hex(4)}"

    @asynccontextmanager
    async def open(self, *, resume: bool = False) -> AsyncGenerator[RunContext]:
        """Every entry enters once. The entries agree on the run and this
        launch's attempt, then each records its own events until it leaves.

        Leaving normally is an entry barrier, after which the leader folds the
        per-rank lines of this attempt into the sinks before they close. An
        entry that raises before the barrier ends the job, and the per-rank
        values of that launch stay only in `metrics-rank<r>.jsonl`.
        `resume` continues the newest resumable run instead of starting one.
        """
        rt = current()
        entries = rt.world.entries
        leader = entries.rank == 0
        proposal = None
        if leader:
            proposal = (await asyncio.to_thread(self._choose, resume), _attempt_id())
        run_id, attempt = (await entries.gather("run", proposal))[0]
        directory = self.runs_root / self.experiment_name / run_id
        context = RunContext(run_id, directory, self.experiment_name, attempt)
        if leader:
            await asyncio.to_thread(_begin, context, rt.model_dump(mode="json"))
        token = _run.set(context)
        try:
            own = _Lines(
                _rank_file(directory, entries.rank),
                local=True,
                rank=entries.rank,
                attempt_id=attempt,
            )
            sinks = [sink.open(context, entries.rank) for sink in self.sinks]
            async with recording(own, *sinks):
                yield context
                # Closed, the file is complete for a leader on another node.
                await own.close()
                await entries.barrier()
                if leader:
                    folded = await asyncio.to_thread(
                        _fold, directory, entries.size, attempt
                    )
                    for step, values in folded.items():
                        for sink in sinks:
                            sink.metrics(step, values, False)
        finally:
            _run.reset(token)
        if leader:
            logger.info("Run finished.")


class _Observed(Protocol):
    @property
    def run(self) -> Run | None: ...


def _resumes(entry: object) -> bool:
    """A run continues where its entry's checkpoint does: at `$auto` with
    `resume: true`."""
    checkpoint = getattr(entry, "checkpoint", None)
    return (
        str(getattr(checkpoint, "path", None)) == AUTO
        and getattr(checkpoint, "resume", None) is True
    )


def observed[E: _Observed, T](
    main: Callable[[E], Coroutine[Any, Any, T]],
) -> Callable[[E], Coroutine[Any, Any, T]]:
    """Run an entry's `main` inside the run its `run` field declares."""

    @wraps(main)
    async def wrapper(entry: E) -> T:
        if entry.run is None:
            return await main(entry)
        async with entry.run.open(resume=_resumes(entry)):
            return await main(entry)

    return wrapper


if __name__ == "__main__":
    import tempfile

    from rich import print

    from flow_control.fc2.observability import events
    from flow_control.fc2.observability import run as package
    from flow_control.fc2.runtime import Entry, Runtime
    from flow_control.fc2.training.checkpoint import Checkpoint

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
        checkpoint: Checkpoint | None = None
        measured: tuple[float, ...] = ()

        @package.observed
        async def main(self) -> str | None:
            await events.step(3)
            events.metrics(3, {"train/loss": 0.5})
            for value in self.measured:
                events.metrics(3, {"profile/seconds": value}, local=True)
            context = package.current_run()
            return context.run_id if context else None

    def lines(path: Path) -> list[dict[str, Any]]:
        return [json.loads(line) for line in path.read_text().splitlines()]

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
        run_id = Runtime(
            device="cpu", entry=_Check(run=declared, measured=(1.0, 2.0))
        ).run()
        assert package._GENERATED.match(run_id), run_id
        directory = Path(root, "smoke", run_id)
        own = lines(directory / "metrics-rank0.jsonl")
        assert [(r["rank"], r["value"]) for r in own] == [(0, 1.0), (0, 2.0)]
        (attempt,) = {r["attempt_id"] for r in own}
        # The global value, then the per-rank values folded into their mean.
        records = [
            (r["step"], r["key"], r["value"])
            for r in lines(directory / "metrics.jsonl")
        ]
        assert records == [(3, "train/loss", 0.5), (3, "profile/seconds", 1.5)]
        meta = json.loads((directory / "meta.json").read_text())
        assert meta["entry"]["run"]["experiment_name"] == "smoke"
        assert (meta["run_id"], meta["attempt_id"]) == (run_id, attempt)
        assert meta["flow_control_version"] and meta["device"] == "cpu"
        assert (directory / "logs").resolve() == LOG_DIR.resolve()
        assert seen == [3] and package.current_run() is None
        print(
            "[green]a declared run records global and folded per-rank metrics[/green]"
        )

        # A committed archival snapshot makes the run resumable, a final one
        # alone does not; a hand-named run is never picked.
        (directory / "checkpoints" / "step_0000001").mkdir(parents=True)
        (directory / "checkpoints" / "step_0000001" / ".metadata").touch()
        for name, tier in (
            ("29991231000000-00000000", "step_0000002_final"),
            ("mine", "a"),
        ):
            (Path(root, "smoke", name, "checkpoints", tier)).mkdir(parents=True)
            (Path(root, "smoke", name, "checkpoints", tier, ".metadata")).touch()
            Path(root, "smoke", name, "checkpoints", tier, "header.json").write_text(
                '{"step": 1}'
            )
        auto = Checkpoint(path=Path(AUTO), resume=True)
        resumed = Runtime(
            device="cpu",
            entry=_Check(run=declared, checkpoint=auto, measured=(5.0,)),
        ).run()
        assert resumed == run_id
        folded = [
            r
            for r in lines(directory / "metrics.jsonl")
            if r["key"] == "profile/seconds"
        ]
        # Only this launch's own line is folded, not the first launch's.
        assert [r["value"] for r in folded] == [1.5, 5.0], folded
        for other in (
            Checkpoint(path=Path(AUTO)),
            Checkpoint(path=directory, resume=True),
        ):
            fresh = Runtime(
                device="cpu", entry=_Check(run=declared, checkpoint=other)
            ).run()
            assert fresh not in (run_id, None), fresh
    print(
        "[green]only a resumed $auto checkpoint continues the newest resumable run[/green]"
    )
