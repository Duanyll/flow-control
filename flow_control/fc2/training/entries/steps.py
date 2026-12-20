"""Step-counted training. Only a completed update advances the restart cursor."""

import asyncio
import math
from collections import deque
from collections.abc import AsyncIterator, Mapping
from itertools import islice
from typing import Literal, Self

from pydantic import PositiveInt, model_validator

from flow_control.fc2.data import Plan, Reader, Source
from flow_control.fc2.data.plans.auto import AutoPlan
from flow_control.fc2.data.plans.base import PLAN_VERSION
from flow_control.fc2.observability import events
from flow_control.fc2.observability.run import Run, observed
from flow_control.fc2.processors import Processor
from flow_control.fc2.rollouts import rollout_seed
from flow_control.fc2.runtime import Actor, Entry, current, entry_registry
from flow_control.utils.logging import get_logger

from ..checkpoint import Checkpoint, saves
from ..dynamics.sft import SFT
from ..metrics import report_update
from ..update import Microbatch, Update
from ..validation import Validation

logger = get_logger(__name__)


@entry_registry.register("steps")
class Steps(Entry):
    """Each epoch visits each row once. The last update uses the remaining rows."""

    type: Literal["steps"] = "steps"
    data: Source
    processor: Processor | None = None
    dynamics: SFT
    steps: PositiveInt
    batch: PositiveInt
    micro_batch: PositiveInt = 1
    seed: int = 0
    plan: Plan = AutoPlan()
    """The order of each epoch. Consecutive rows of a batch go to different ranks."""
    concurrency: PositiveInt = 4
    checkpoint: Checkpoint | None = None
    validation: Validation | None = None
    run: Run | None = None

    @model_validator(mode="after")
    def check_processor(self) -> Self:
        if not self.data.prepared and self.processor is None:
            raise ValueError("Training on raw rows requires a processor")
        if self.data.prepared and self.processor is not None:
            raise ValueError("Omit processor for training on prepared rows")
        return self

    def validate_actors(self, actors: Mapping[str, Actor]) -> None:
        if self.dynamics.dit.resolve(actors).learn is None:
            raise ValueError(
                f"SFT requires 'learn' on actor {self.dynamics.dit.name!r}"
            )

    async def _rows(
        self, tasks: asyncio.TaskGroup, data: Reader, indices: list[int]
    ) -> AsyncIterator[Microbatch]:
        """Overlap local reads with training and give every rank the same number of rounds."""
        world = current().world.entries
        source = iter(indices[world.rank :: world.size])
        pending = deque(
            tasks.create_task(data.get(i)) for i in islice(source, self.concurrency)
        )
        group = self.dynamics.dit.get().shard_group
        for start in range(0, len(indices), self.micro_batch * world.size):
            batch = []
            while pending and len(batch) < self.micro_batch:
                batch.append(await pending.popleft())
                if (index := next(source, None)) is not None:
                    pending.append(tasks.create_task(data.get(index)))
            # An entirely empty replica still owes a gradient reduction. Other
            # empty shard members already participate via passive launches.
            if not batch and (group is None or group.rank() == 0):
                yield Microbatch([await data.get(indices[start])], padding=True)
            else:
                yield Microbatch(batch)

    async def _batches(
        self, data: Reader, step: int
    ) -> AsyncIterator[tuple[int, list[int], bool]]:
        # Epoch orders are reproducible, so interrupted prefetch never skips
        # or duplicates a training row.
        size = len(data)
        per_epoch = (size + self.batch - 1) // self.batch
        while step < self.steps:
            epoch, offset = divmod(step, per_epoch)
            order = await asyncio.to_thread(
                self.plan.order, data, seed=self.seed, epoch=epoch
            )
            for start in range(offset * self.batch, size, self.batch):
                end = start + self.batch
                yield epoch, order[start:end], end >= size
                step += 1
                if step == self.steps:
                    break

    @observed
    async def main(self) -> float | None:
        model = self.dynamics.dit.get()
        model.check_training_mesh()
        if self.checkpoint:
            self.checkpoint.check_path()

        async with self.data.open() as data:
            if self.processor is not None:
                data = data.map(self.processor.prepare_training_row)
            if len(data) == 0:
                raise ValueError("Training requires at least one row")
            plan = dict(
                size=len(data),
                batch=self.batch,
                plan=rollout_seed(0, PLAN_VERSION, self.plan.model_dump_json()),
                seed=self.seed,
            )
            step = 0
            if self.checkpoint and self.checkpoint.resume:
                step, _ = await self.checkpoint.restore(model, plan)
                logger.info("Resumed step %d from %s", step, self.checkpoint.path)
            return await self._run(data, plan, step)

    async def _run(self, data: Reader, plan: dict[str, int], step: int) -> float | None:
        world = current().world.entries
        dynamics = self.dynamics
        if self.processor is not None:
            # The processor knows which of its fields may hold a posterior.
            fields = self.processor.posterior_fields
            dynamics = dynamics.model_copy(update={"posterior_fields": fields})
        model = dynamics.dit.get()
        loss = None
        if self.validation is not None:
            await self.validation.run(step, self._shared(data), start=True)
        async with saves(self.checkpoint, model, plan, self.steps) as save:
            async for epoch, indices, end_epoch in self._batches(data, step):
                await events.step(step)
                async with asyncio.TaskGroup() as tasks:
                    rows = self._rows(tasks, data, indices)
                    # FSDP averages across ranks. Use the true global count,
                    # including when the last round has an empty rank.
                    metrics = await dynamics.update(
                        Update(
                            rows,
                            self.seed,
                            epoch,
                            world.size / len(indices),
                            rounds=math.ceil(
                                len(indices) / (self.micro_batch * world.size)
                            ),
                        )
                    )
                    loss = metrics["loss"]
                step += 1
                if end_epoch:
                    await model.update_epoch()
                report_update(step, self.steps, metrics)
                await save(step)
                if self.validation is not None:
                    await self.validation.run(step, self._shared(data))
        return loss

    def _shared(self, data: Reader) -> Reader | None:
        """Reuse the prepared reader. LMDB allows only one handle per process."""
        validation = self.validation
        if (
            validation is not None
            and self.data.prepared
            and validation.data == self.data
        ):
            return data
        return None
