"""Report what happened at a step. No collective and no wait on another rank.

Producers call `metrics`, `artifact` and `step` from the entry program. A run
opens the sinks that record them; without a run the calls do nothing.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import SerializeAsAny

from flow_control.fc2.runtime import Config
from flow_control.utils.registry import Registry, RegistryUnion


@dataclass(frozen=True, slots=True)
class RunContext:
    """The run the entries agreed on."""

    run_id: str
    directory: Path
    """`runs_root/experiment_name/run_id`."""
    experiment_name: str
    attempt_id: str
    """This launch of the run, one of several when a later launch resumes it."""


class Sink:
    """Records the events of this rank. Calls arrive on the loop thread, in
    program order. `metrics` and `artifact` return without waiting."""

    def metrics(self, step: int, values: Mapping[str, float], local: bool) -> None: ...

    def artifact(
        self, step: int, name: str, path: Path, caption: str | None
    ) -> None: ...

    async def step(self, step: int) -> None: ...

    async def close(self) -> None: ...


class BaseSink(Config, ABC):
    """What a run records and where. `open` runs once per entry rank."""

    @abstractmethod
    def open(self, run: RunContext, rank: int) -> Sink:
        """This rank's recorder. `rank` is the entry rank; 0 is the leader."""


sink_registry = Registry("fc2.sink", base=BaseSink)
SinkSpec = SerializeAsAny[Annotated[BaseSink, RegistryUnion(sink_registry, "type")]]

_sinks: ContextVar[tuple[Sink, ...]] = ContextVar("fc2_sinks", default=())


def metrics(step: int, values: Mapping[str, float], *, local: bool = False) -> None:
    """Scalars of `step`.

    By default every entry reports the same global values and a sink records
    them once. With `local` the values are this rank's own measurement, such
    as a timing, and a sink records them with the rank.
    """
    for sink in _sinks.get():
        sink.metrics(step, values, local)


def artifact(step: int, name: str, path: Path, *, caption: str | None = None) -> None:
    """A file this rank has finished writing, such as a preview image."""
    for sink in _sinks.get():
        sink.artifact(step, name, path, caption)


async def step(step: int) -> None:
    """Every entry awaits this before it starts the work of `step`."""
    for sink in _sinks.get():
        await sink.step(step)


@asynccontextmanager
async def recording(*sinks: Sink) -> AsyncGenerator[None]:
    """Record the events of this task and the tasks it starts, then close the sinks."""
    token = _sinks.set(_sinks.get() + sinks)
    try:
        yield
    finally:
        _sinks.reset(token)
        for sink in sinks:
            await sink.close()
