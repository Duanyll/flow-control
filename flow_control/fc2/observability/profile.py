"""Per-rank `torch.profiler` traces of one step, as a run sink.

The `profile` sink starts a trace at the first `events.step` at or after its
`step` and stops it at the next `events.step` or when the run closes. A
`profiler` actor owns each rank's Kineto session: Kineto starts and stops on
the device thread, inside the `@op.world` functions below, which every entry
reaches at the same `events.step`.
"""

import sys
from pathlib import Path
from typing import Literal

from pydantic import PrivateAttr
from torch.profiler import ProfilerActivity, _ExperimentalConfig, profile

from flow_control.fc2.runtime import Actor, ActorName, Binding, current, op
from flow_control.fc2.runtime import actor_registry as actors
from flow_control.utils import device as devutil
from flow_control.utils.logging import get_logger

from .events import BaseSink, RunContext, Sink, sink_registry

logger = get_logger(__name__)


@actors.register("profiler")
class Profiler(Actor):
    """This rank's `torch.profiler` session. Declare it once and name it in
    every placement, on every entry rank and on the workers to trace."""

    type: Literal["profiler"] = "profiler"

    _trace: profile | None = PrivateAttr(default=None)

    def sleep(self) -> None:
        """Keep a running trace: a placement switch inside the profiled step
        does not cut it."""

    def close(self) -> None:
        if self._trace is not None:  # the run failed inside the profiled step
            logger.warning("Dropping the unfinished trace of %r", self.name)
            self._trace.stop()
            self._trace = None

    def start(self, *, record_shapes: bool, with_stack: bool) -> None:
        device = getattr(ProfilerActivity, self.device.type.upper(), None)
        self._trace = profile(
            # On a CPU job the device's activity is CPU itself; torch rejects a
            # repeated activity.
            activities=list({ProfilerActivity.CPU, device or ProfilerActivity.CPU}),
            record_shapes=record_shapes,
            with_stack=with_stack,
            # Kineto records the CPU ops of the thread that starts it only. The
            # loop thread runs the coroutines' tensor math, worker threads decode.
            experimental_config=_ExperimentalConfig(profile_all_threads=True),
        )
        self._trace.start()

    def stop(self, path: Path) -> None:
        """Wait for the device so the step's tail kernels are in the trace, then
        write it as a gzipped Chrome trace."""
        if self._trace is None:  # a worker that did not host it at the start
            return
        devutil.synchronize(self.device)
        trace, self._trace = self._trace, None
        trace.stop()
        path.parent.mkdir(parents=True, exist_ok=True)
        trace.export_chrome_trace(str(path))
        logger.info("Profiler trace written to %s", path)


def _hosted(profiler: str) -> Profiler | None:
    """This rank's profiler, or None on a rank that runs no entry and does not host it."""
    rt = current()
    actor = Binding(profiler, Profiler).resolve(rt.actors)
    try:
        rt.require(actor)
    except RuntimeError as error:
        if rt.world.entries.rank < 0:
            return None
        raise RuntimeError(
            f"The profile sink traces every entry rank, but actor {profiler!r} is "
            f"asleep on entry rank {rt.world.rank}. Name it in every placement."
        ) from error
    return actor


@op.world
def start_trace(profiler: str, record_shapes: bool, with_stack: bool) -> None:
    if (actor := _hosted(profiler)) is not None:
        actor.start(record_shapes=record_shapes, with_stack=with_stack)


@op.world
def stop_trace(profiler: str, output_dir: str, tag: str) -> None:
    if (actor := _hosted(profiler)) is not None:
        rank = current().world.rank
        actor.stop(Path(output_dir) / f"{tag}_rank{rank}.json.gz")


@sink_registry.register("profile")
class Profile(BaseSink):
    """One `torch.profiler` (Kineto) trace per rank of one step of the run,
    exported as a gzipped Chrome trace: CPU ops of every thread (FSDP's
    `FSDP::*` ranges included), accelerator kernels with their grid and block
    dims, memcpys and the collective kernels."""

    type: Literal["profile"] = "profile"
    profiler: ActorName[Profiler]
    output_dir: Path
    """Traces land here as `step<s>_rank<r>.json.gz`, `s` the step traced."""
    step: int = 1
    """The trace covers the first step at or after this one, until the next
    step or the end of the run. Step 0 pays the lazy initialization
    (autotuning, allocator growth), hence the default. Inference has only
    step 0, which traces its whole sampling loop."""
    record_shapes: bool = False
    with_stack: bool = False
    """Python stack per op: a much heavier trace, but it attributes launch-side
    time to the code that issued it."""

    def open(self, run: RunContext, rank: int) -> Sink:
        return _Trace(self)


class _Trace(Sink):
    def __init__(self, config: Profile) -> None:
        self.config = config
        self.tag: str | None = None  # while tracing
        self.done = False

    async def step(self, step: int) -> None:
        config = self.config
        if self.tag is not None:
            await self._stop(self.tag)
        elif not self.done and step >= config.step:
            logger.info("Profiling step %d; traces -> %s", step, config.output_dir)
            await start_trace(
                config.profiler.name, config.record_shapes, config.with_stack
            )
            self.tag = f"step{step}"

    async def _stop(self, tag: str) -> None:
        self.tag, self.done = None, True
        await stop_trace(self.config.profiler.name, str(self.config.output_dir), tag)

    async def close(self) -> None:
        if sys.exception() is not None:
            # A failing program leaves the entries at different points, so no
            # collective; the actor's close drops an open trace.
            return
        if self.tag is not None:
            await self._stop(self.tag)
        elif not self.done:
            logger.warning(
                "The run ended before step %d; the profile sink wrote no trace",
                self.config.step,
            )


if __name__ == "__main__":
    import gzip
    import json
    import tempfile
    import threading
    from typing import Any

    import torch
    from rich import print

    from flow_control.fc2.observability import events
    from flow_control.fc2.observability.run import Run, observed
    from flow_control.fc2.runtime import Entry, Runtime, entry_registry

    @actors.register("_toy")
    class _Toy(Actor):
        type: Literal["_toy"] = "_toy"

        @op
        def work(self, label: str) -> torch.Tensor:
            with torch.profiler.record_function(f"device/{label}"):
                return torch.ones(32, 32) @ torch.ones(32, 32)

    @entry_registry.register("_profiled")
    class _Profiled(Entry):
        type: Literal["_profiled"] = "_profiled"
        run: Run
        toy: ActorName[_Toy]
        steps: tuple[int, ...]
        fail_at: int | None = None

        @observed
        async def main(self) -> None:
            toy = self.toy.get()
            for step in self.steps:
                await events.step(step)
                with torch.profiler.record_function(f"loop/{step}"):
                    torch.ones(8).sum()
                await toy.work(f"{step}")
                # The profiler sleeps in `other`; the trace goes on.
                async with current().placement("other"):
                    await toy.work(f"{step}/other")
                if step == self.fail_at:
                    raise ValueError("the entry fails inside the profiled step")

    def run(root: str, *steps: int, **settings: Any) -> None:
        sink = Profile.model_validate({"profiler": "profiler", "output_dir": root})
        entry = {"toy": "toy", "steps": steps, "fail_at": settings.pop("fail_at", None)}
        Runtime.model_validate(
            {
                "device": "cpu",
                "actors": {"profiler": Profiler(), "toy": _Toy()},
                "placements": {"other": {"toy": "default"}},
                "entry": _Profiled.model_validate(
                    entry
                    | {
                        "run": Run(
                            experiment_name="p", runs_root=Path(root), sinks=(sink,)
                        )
                    }
                ),
                **settings,
            }
        ).run()

    def traced(root: str) -> dict[str, dict[str, set[int]]]:
        """Per trace file, the threads of each labelled range."""
        found: dict[str, dict[str, set[int]]] = {}
        for path in Path(root).glob("*.json.gz"):
            with gzip.open(path, "rt") as file:
                trace = json.load(file)["traceEvents"]
            ranges = found.setdefault(path.name, {})
            for event in trace:
                name = str(event.get("name", ""))
                if name.startswith(("device/", "loop/")):
                    ranges.setdefault(name, set()).add(event["tid"])
        return found

    device = threading.get_native_id()  # Runtime.run serves the device here
    with tempfile.TemporaryDirectory() as root:
        run(root, 0, 2, 5)  # no step 1: the trace covers step 2
        ((name, ranges),) = traced(root).items()
        assert name == "step2_rank0.json.gz", name
        assert ranges.keys() == {"device/2", "device/2/other", "loop/2"}, ranges
        assert ranges["device/2"] == ranges["device/2/other"] == {device}, ranges
        assert ranges["loop/2"] != {device}, ranges
    print("[green]step 2 traced across a switch, device and loop threads[/green]")

    def fails(root: str, *steps: int, **settings: Any) -> str:
        try:
            run(root, *steps, **settings)
        except (RuntimeError, ValueError) as error:
            return str(error)
        raise AssertionError("the run did not fail")

    with tempfile.TemporaryDirectory() as root:
        run(root, 0, 1)  # the end of the run stops the trace of step 1
        assert traced(root).keys() == {"step1_rank0.json.gz"}
        Path(root, "step1_rank0.json.gz").unlink()
        run(root, 0)  # never reaches step 1: a warning
        # A failure inside the traced step writes nothing and does not wait.
        assert "inside the profiled step" in fails(root, 0, 1, fail_at=1)
        error = fails(root, 1, initial="other")
        assert "'profiler' is asleep on entry rank 0" in error, error
        assert not traced(root)
    print("[green]the run's end stops a trace; failures and no step write none[/green]")
