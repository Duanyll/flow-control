"""One prompt batch per optimizer step. Sampling and scoring can run on other actors."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping
from typing import Any, Literal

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


class BaseRollouts(Entry, ABC):
    data: Source
    processor: Processor
    dynamics: RolloutDynamics
    rollout: RolloutProgram
    steps: PositiveInt
    prompts: PositiveInt = 1
    micro_batch: PositiveInt = 1
    concurrency: PositiveInt = 4
    seed: int = 0
    checkpoint: Checkpoint | None = None

    def validate_actors(self, actors: Mapping[str, Actor]) -> None:
        self.dynamics.validate_policy(self.dynamics.dit.resolve(actors))

    @abstractmethod
    def batches(
        self, reader: Reader, start: int, tasks: asyncio.TaskGroup
    ) -> AsyncIterator[list[Row]]:
        """Yield locally scored candidates in optimizer order."""

    async def sample(self, reader: Reader, step: int, version: int) -> dict[int, Any]:
        entries = current().world.entries
        groups: dict[int, Any] = {}

        async def generate(prompt_id: int) -> None:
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

            groups[prompt_id] = await self.rollout.sample(
                prompt, seed=group_seed, sample_one=sample_one
            )

        slots = range(entries.rank, self.prompts, entries.size)
        await for_each(generate, slots, limit=self.concurrency)
        return groups

    async def finish(self, groups: dict[int, Any]) -> list[Row]:
        results: dict[int, list[Row]] = {}

        async def finish_one(i: int) -> None:
            results[i] = await self.rollout.finish(
                groups.pop(i), processor=self.processor
            )

        await for_each(finish_one, sorted(groups), limit=self.concurrency)
        return [row | {"prompt_id": i} for i in sorted(results) for row in results[i]]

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
            async for rows in self.batches(reader, step, tasks):
                loss = await self.update(rows, step)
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

    async def batches(
        self, reader: Reader, start: int, tasks: asyncio.TaskGroup
    ) -> AsyncIterator[list[Row]]:
        for step in range(start, self.steps):
            async with current().placement(self.placement):
                if self.placement is not None:
                    # Remote targets may still be waking after our local switch.
                    await current().barrier()
                else:
                    await current().world.entries.barrier()
                rows = await self.finish(await self.sample(reader, step, step))
            yield rows


@entry_registry.register("lookahead")
class LookaheadRollouts(BaseRollouts):
    """Fixed placement. Only finish may overlap the optimizer update."""

    type: Literal["lookahead"] = "lookahead"

    async def batches(
        self, reader: Reader, start: int, tasks: asyncio.TaskGroup
    ) -> AsyncIterator[list[Row]]:
        pending = None
        for step in range(start, self.steps):
            # All updates to the shared policy must finish before sampling.
            await current().world.entries.barrier()
            version = start if pending is None else step - 1
            groups = await self.sample(reader, step, version)
            scoring = tasks.create_task(self.finish(groups))
            if pending is not None:
                # The reward gather in update also ensures that all entries
                # have finished reading the policy for the next batch.
                yield await pending
            pending = scoring
        if pending is not None:
            yield await pending
