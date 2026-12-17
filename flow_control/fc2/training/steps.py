"""Step-counted training. Only a completed update advances the restart cursor."""

import asyncio
import random
import tempfile
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import PositiveFloat, PositiveInt

from flow_control.fc2.data import Reader
from flow_control.fc2.models import LearnableMixin
from flow_control.fc2.runtime import Config, Row
from flow_control.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class Update:
    """One optimizer update, including its possibly short final microbatch."""

    rows: AsyncIterator[list[Row]]
    seed: int
    epoch: int
    loss_scale: float


class Checkpoint(Config):
    """Atomically replace a single restart file at intervals and at completion."""

    path: Path
    seconds: PositiveFloat = 1800
    resume: bool = False

    def write(self, state: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.path.parent) as directory:
            tmp = Path(directory, "checkpoint.pt")
            torch.save(state, tmp)
            tmp.replace(self.path)

    async def restore(self, model: LearnableMixin, plan: dict[str, int]) -> int:
        state = await asyncio.to_thread(
            torch.load, self.path, map_location="cpu", weights_only=True
        )
        for key, value in plan.items():
            if state[key] != value:
                raise ValueError(
                    f"Cannot resume {self.path}: {key} changed from {state[key]} to {value}"
                )
        await model.restore(state["model"])
        return state["step"]


class Steps(Config):
    """Each epoch visits each row once. The last update uses the remaining rows."""

    type: Literal["steps"] = "steps"
    steps: PositiveInt
    batch: PositiveInt
    micro_batch: PositiveInt = 1
    seed: int = 0
    shuffle: bool = True
    concurrency: PositiveInt = 4
    checkpoint: Checkpoint | None = None

    def order(self, size: int, epoch: int) -> list[int]:
        indices = list(range(size))
        if self.shuffle:
            random.Random(self.seed + epoch).shuffle(indices)
        return indices

    async def _rows(
        self, tasks: asyncio.TaskGroup, data: Reader, indices: list[int]
    ) -> AsyncIterator[list[Row]]:
        """Overlap fetching/encoding with training but consume in plan order."""
        source = iter(indices)
        pending = deque(
            tasks.create_task(data.get(i)) for i in islice(source, self.concurrency)
        )
        batch = []
        while pending:
            batch.append(await pending.popleft())
            if (index := next(source, None)) is not None:
                pending.append(tasks.create_task(data.get(index)))
            if len(batch) == self.micro_batch or not pending:
                yield batch
                batch = []

    async def run(
        self,
        data: Reader,
        update: Callable[[Update], Awaitable[float]],
        model: LearnableMixin,
    ) -> float | None:
        size = len(data)
        if size == 0:
            raise ValueError("Training requires at least one row")
        plan = dict(size=size, batch=self.batch, shuffle=self.shuffle, seed=self.seed)
        checkpoint = self.checkpoint
        step = 0
        if checkpoint and checkpoint.resume:
            step = await checkpoint.restore(model, plan)
            logger.info("Resumed step %d from %s", step, checkpoint.path)

        # Only the committed step matters. Epoch permutations are reproducible,
        # so an interrupted prefetch never skips or duplicates a training row.
        per_epoch = (size + self.batch - 1) // self.batch
        last_save = time.monotonic()
        loss = None
        while step < self.steps:
            epoch, offset = divmod(step, per_epoch)
            order = await asyncio.to_thread(self.order, size, epoch)
            for start in range(offset * self.batch, size, self.batch):
                indices = order[start : start + self.batch]
                async with asyncio.TaskGroup() as tasks:
                    rows = self._rows(tasks, data, indices)
                    loss = await update(
                        Update(rows, self.seed, epoch, 1.0 / len(indices))
                    )
                step += 1
                logger.info("step %d/%d  train/loss %.7g", step, self.steps, loss)
                if checkpoint and (
                    step == self.steps
                    or time.monotonic() - last_save >= checkpoint.seconds
                ):
                    await asyncio.to_thread(
                        checkpoint.write,
                        {**plan, "step": step, "model": await model.training_state()},
                    )
                    last_save = time.monotonic()
                    logger.info("Saved step %d to %s", step, checkpoint.path)
                if step == self.steps:
                    break
        return loss
