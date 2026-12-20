"""Checkpoint a completed optimizer update. Only the actor sees live model state.

A snapshot pairs the model's training state with the entry's progress: the plan
it must match on resume, the committed step and `state`, named JSON values the
entry carries between updates on behalf of its algorithm. When to save and
what to resume is decided here; `flow_control.fc2.checkpoints` stores it.
"""

import asyncio
import time
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

from pydantic import PositiveFloat

from flow_control.fc2.checkpoints import dcp, single
from flow_control.fc2.checkpoints.manifest import check_plan
from flow_control.fc2.models import LearnableMixin
from flow_control.fc2.runtime import Config, current
from flow_control.utils.logging import get_logger

logger = get_logger(__name__)


class Checkpoint(Config):
    """A .pt file on one rank, or a DCP directory on any number of ranks."""

    path: Path
    seconds: PositiveFloat = 1800
    resume: bool = False

    def check_path(self) -> None:
        if self.path.suffix == ".pt" and current().world.entries.size > 1:
            raise ValueError(
                "Sharded training requires a checkpoint directory instead of a .pt file"
            )

    async def save(
        self,
        model: LearnableMixin,
        plan: dict[str, int],
        step: int,
        state: Mapping[str, Any],
    ) -> asyncio.Future[Any] | None:
        progress = {**plan, "step": step, "state": dict(state)}
        if self.path.suffix == ".pt":
            snapshot = {**progress, "model": await model.training_state()}
            await asyncio.to_thread(single.write, self.path, snapshot)
            logger.info("Saved step %d to %s", step, self.path)
            return None
        return asyncio.wrap_future(await dcp.start_save(model, self.path, progress))

    async def restore(
        self, model: LearnableMixin, plan: dict[str, int]
    ) -> tuple[int, dict[str, Any]]:
        """The committed step and the named state saved with it."""
        if self.path.suffix != ".pt":
            progress = await dcp.load(model, self.path, plan)
        else:
            progress = await asyncio.to_thread(single.read, self.path)
            check_plan(self.path, progress, plan)
            await model.restore(progress["model"])
        return progress["step"], progress.get("state", {})


_NO_STATE: Mapping[str, Any] = MappingProxyType({})


class Save(Protocol):
    async def __call__(self, step: int, state: Mapping[str, Any] = ...) -> None:
        """Save `step` if it is due. `state` is the entry's named state as of
        that step: JSON values, equal on every entry."""


@asynccontextmanager
async def saves(
    checkpoint: Checkpoint | None,
    model: LearnableMixin,
    plan: dict[str, int],
    target: int,
) -> AsyncGenerator[Save]:
    """Save completed updates on the leader's clock. Keep one upload in flight."""
    last = time.monotonic()
    pending = None

    async def save(step: int, state: Mapping[str, Any] = _NO_STATE) -> None:
        nonlocal pending, last
        if checkpoint is None:
            return
        if step != target and not await current().world.entries.broadcast(
            time.monotonic() - last >= checkpoint.seconds
        ):
            return
        if pending is not None:
            await asyncio.shield(pending)
        pending = await checkpoint.save(model, plan, step, state)
        last = time.monotonic()

    try:
        yield save
    finally:
        if pending is not None:
            await pending
