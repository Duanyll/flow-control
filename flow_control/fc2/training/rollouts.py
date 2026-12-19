"""One prompt batch per optimizer step. Sampling and scoring can run on other actors."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from functools import partial
from typing import Literal

from pydantic import PositiveInt

from flow_control.fc2.data import Reader, Source
from flow_control.fc2.models import DiT
from flow_control.fc2.processors import Processor
from flow_control.fc2.rollouts import RolloutProgram, rollout_seed
from flow_control.fc2.runtime import (
    Actor,
    Entry,
    Row,
    current,
    entry_registry,
    for_each,
)
from flow_control.fc2.samplers import Sampler
from flow_control.utils.logging import get_logger

from .checkpoint import Checkpoint, saves
from .ranking import rank_rows
from .rollout_base import RolloutDynamics
from .update import Microbatch, Update

logger = get_logger(__name__)

type Pending = list[asyncio.Task[list[Row]]]
type Launch = Callable[[int, int], Awaitable[Pending]]


class BaseRollouts(Entry, ABC):
    data: Source
    processor: Processor
    dynamics: RolloutDynamics
    rollout: RolloutProgram
    steps: PositiveInt
    prompts: PositiveInt = 1
    micro_batch: PositiveInt = 1
    concurrency: PositiveInt = 4
    max_in_flight: PositiveInt | None = None
    seed: int = 0
    checkpoint: Checkpoint | None = None

    def validate_actors(self, actors: Mapping[str, Actor]) -> None:
        self.dynamics.validate_policy(self.dynamics.dit.resolve(actors))

    @abstractmethod
    def batches(self, start: int, launch: Launch) -> AsyncIterator[list[Row]]:
        """Yield locally scored candidates in optimizer order."""

    async def start(
        self,
        reader: Reader,
        tasks: asyncio.TaskGroup,
        capacity: asyncio.Semaphore,
        step: int,
        version: int,
    ) -> Pending:
        """Return when every local program has released the sampling policy."""
        entries = current().world.entries
        groups: dict[int, asyncio.Task[list[Row]]] = {}

        async def generate(prompt_id: int, sampled: asyncio.Event) -> list[Row]:
            index = (step * self.prompts + prompt_id) % len(reader)
            prompt = await reader.get(index)
            key = prompt["key"]
            group_seed = rollout_seed(self.seed, step, prompt_id, key)

            async def sample_one(
                row: Row, *, seed: int, sampler: Sampler, variant: str | None = None
            ) -> Row:
                candidate = self.processor.initialize_latents(row, seed) | {
                    "prompt_key": key,
                    "key": f"{key}:{prompt_id}:{seed}",
                    "sample_seed": seed,
                    "policy_version": version,
                }
                return await self.dynamics.sample(candidate, seed, sampler, variant)

            rows = await self.rollout.run(
                prompt,
                seed=group_seed,
                sample_one=sample_one,
                processor=self.processor,
                sampled=sampled.set,
            )
            return [row | {"prompt_id": prompt_id} for row in rows]

        async def start_one(i: int) -> None:
            await capacity.acquire()
            sampled = asyncio.Event()

            def done(_: asyncio.Task[list[Row]]) -> None:
                # Returning without an early signal releases both slots.
                sampled.set()
                capacity.release()

            job = groups[i] = tasks.create_task(generate(i, sampled))
            job.add_done_callback(done)
            await sampled.wait()

        slots = range(entries.rank, self.prompts, entries.size)
        await for_each(start_one, slots, limit=self.concurrency)
        return [groups[i] for i in slots]

    @staticmethod
    async def finish(groups: Pending) -> list[Row]:
        return [row for group in groups for row in await group]

    async def update(self, rows: list[Row], step: int) -> float:
        entries = current().world.entries
        ranked, counts, batch = await rank_rows(self.rollout, rows)
        total = len(batch.rewards)
        if entries.rank == 0:
            logger.info(
                "batch %d  rows %d  trained %d  reward %.6g",
                step,
                total,
                sum(counts),
                float(batch.combined.mean()),
            )
        rounds = max(1, (max(counts) + self.micro_batch - 1) // self.micro_batch)

        async def microbatches() -> AsyncIterator[Microbatch]:
            group = self.dynamics.dit.get().shard_group
            shard = group.size() if group is not None else 1
            leader = entries.rank // shard * shard
            replica_rows = max(counts[leader : leader + shard])
            for start in range(0, rounds * self.micro_batch, self.micro_batch):
                chunk = ranked[start : start + self.micro_batch]
                # One graph per empty replica. Other shards join passively.
                padding = entries.rank == leader and start >= replica_rows
                yield Microbatch(chunk, padding=padding)

        update = Update(microbatches(), self.seed, step, entries.size / total, rounds)
        return await self.dynamics.update(update)

    async def main(self) -> float | None:
        policy = self.dynamics.dit.get()
        policy.check_training_mesh()
        if self.checkpoint:
            self.checkpoint.check_path()
        async with self.data.open() as reader:
            if not len(reader):
                raise ValueError("Rollout training needs at least one prompt")
            if not self.data.prepared:
                reader = reader.map(self.processor.prepare_inference_row)
            return await self._run(reader, policy)

    async def _run(self, reader: Reader, policy: DiT) -> float | None:
        entries = current().world.entries
        plan = dict(
            size=len(reader),
            prompts=self.prompts,
            rollout=rollout_seed(0, self.rollout.model_dump_json()),
            seed=self.seed,
        )
        checkpoint = self.checkpoint
        step = 0
        if checkpoint and checkpoint.resume:
            step = await checkpoint.restore(policy, plan)
        loss = None
        # Resume re-samples from the committed step. Pending scores and
        # prefetched candidates live only for the duration of this entry.
        async with (
            saves(checkpoint, policy, plan, self.steps) as save,
            asyncio.TaskGroup() as tasks,
        ):
            capacity = asyncio.Semaphore(self.max_in_flight or 2 * self.concurrency)
            launch = partial(self.start, reader, tasks, capacity)
            async for rows in self.batches(step, launch):
                loss = await self.update(rows, step)
                del rows
                await policy.update_epoch()
                step += 1
                if entries.rank == 0:
                    logger.info("step %d/%d  train/loss %.7g", step, self.steps, loss)
                await save(step)
        return loss


@entry_registry.register("bulk")
class BulkRollouts(BaseRollouts):
    type: Literal["bulk"] = "bulk"
    placement: str | None = None

    async def batches(self, start: int, launch: Launch) -> AsyncIterator[list[Row]]:
        for step in range(start, self.steps):
            async with current().placement(self.placement):
                if self.placement is not None:
                    # Remote targets may still be waking after our local switch.
                    await current().barrier()
                else:
                    await current().world.entries.barrier()
                rows = await self.finish(await launch(step, step))
            yield rows
            del rows


@entry_registry.register("lookahead")
class LookaheadRollouts(BaseRollouts):
    """Fixed placement. Work after sampled() may overlap the optimizer update."""

    type: Literal["lookahead"] = "lookahead"

    async def batches(self, start: int, launch: Launch) -> AsyncIterator[list[Row]]:
        pending = None
        for step in range(start, self.steps):
            # All updates to the shared policy must finish before sampling.
            await current().world.entries.barrier()
            version = start if pending is None else step - 1
            groups = await launch(step, version)
            if pending is not None:
                # The reward gather in update also ensures that all entries
                # have finished reading the policy for the next batch.
                yield await self.finish(pending)
            pending = groups
        if pending is not None:
            yield await self.finish(pending)
