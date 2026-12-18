"""One prompt batch per optimizer step. Sampling and scoring can run on other actors."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping
from typing import Annotated, Literal

import torch
import torch.distributed as dist
from pydantic import Field, PositiveInt
from torch import Tensor

from flow_control.fc2.data import Reader, Source
from flow_control.fc2.models import DiT
from flow_control.fc2.processors import Processor
from flow_control.fc2.runtime import (
    Actor,
    ActorName,
    Entry,
    Row,
    actor_registry,
    current,
    entry_registry,
    for_each,
    host,
    op,
    rpc,
)
from flow_control.utils.logging import get_logger

from .checkpoint import Checkpoint, saves
from .rollout_base import RolloutDynamics, rollout_seed
from .update import Microbatch, Update

logger = get_logger(__name__)


class ImageReward(Actor, ABC):
    @abstractmethod
    async def score(self, image: Tensor) -> Tensor:
        """Return a scalar for a decoded BCHW image in [0, 1]."""


@actor_registry.register("brightness")
class BrightnessReward(ImageReward):
    """A simple image reward for exercising the full rollout path."""

    type: Literal["brightness"] = "brightness"

    @rpc
    async def score(self, image: Tensor) -> Tensor:
        return await self._score(image)

    @op
    def _score(self, image: Tensor) -> Tensor:
        return image.float().mean()


def _advantages(scores: Tensor) -> Tensor:
    """One reward per candidate. Normalize within each prompt, then over the batch."""

    def normalize(x: Tensor) -> Tensor:
        return (x - x.mean(-1, keepdim=True)) / (
            x.std(-1, correction=0, keepdim=True) + 1e-4
        )

    return normalize(normalize(scores).flatten())


class BaseRollouts(Entry, ABC):
    data: Source
    processor: Processor
    dynamics: RolloutDynamics
    reward: ActorName[ImageReward]
    steps: PositiveInt
    prompts: PositiveInt = 1
    candidates: Annotated[int, Field(ge=2)] = 2
    micro_batch: PositiveInt = 1
    concurrency: PositiveInt = 4
    seed: int = 0
    checkpoint: Checkpoint | None = None

    @property
    def batch(self) -> int:
        return self.prompts * self.candidates

    def validate_actors(self, actors: Mapping[str, Actor]) -> None:
        self.dynamics.validate_policy(self.dynamics.dit.resolve(actors))

    @abstractmethod
    def batches(
        self, reader: Reader, start: int, tasks: asyncio.TaskGroup
    ) -> AsyncIterator[list[Row]]:
        """Yield locally scored candidates in optimizer order."""

    async def sample(self, reader: Reader, step: int, version: int) -> list[Row]:
        entries = current().world.entries
        slots = range(entries.rank, self.batch, entries.size)
        group = self.dynamics.dit.get().shard_group
        if not slots and (group is None or group.rank() == 0):
            # Preserve the algorithm's replay inputs for a completely empty replica.
            slots = range(1)
        prepared: dict[int, Row] = {}
        candidates: dict[int, Row] = {}

        async def prepare(prompt: int) -> None:
            index = (step * self.prompts + prompt) % len(reader)
            prepared[prompt] = await reader.get(index)

        async def generate(slot: int) -> None:
            row = prepared[slot // self.candidates]
            key = f"{row['key']}:{slot}"
            seed = rollout_seed(self.seed, step, key, "sample")
            request = self.processor.initialize_latents(row, seed)
            candidate = request | {
                "prompt_key": row["key"],
                "key": key,
                "policy_version": version,
            }
            candidates[slot] = await self.dynamics.sample(candidate, seed)

        # Reuse each prompt's encodings across its local candidates.
        prompts = dict.fromkeys(slot // self.candidates for slot in slots)
        await for_each(prepare, prompts, limit=self.concurrency)
        await for_each(generate, slots, limit=self.concurrency)
        return [candidates[slot] for slot in slots]

    async def score(self, rows: list[Row]) -> list[Row]:
        reward = self.reward.get()

        async def evaluate(i: int) -> None:
            row = rows[i]
            image = await self.processor.decode_output(row["clean_latents"], row)
            value = await reward.score(image)
            rows[i] = row | {"reward": float(await host(value))}

        await for_each(evaluate, range(len(rows)), limit=self.concurrency)
        return rows

    async def update(self, rows: list[Row], step: int) -> float:
        entries = current().world.entries
        # Interleave candidates from the same prompt across ranks. Only this
        # foreground task issues collectives, even with scoring in flight.
        scores = torch.zeros(self.batch)
        local = scores[entries.rank :: entries.size]
        for i in range(len(local)):
            local[i] = rows[i]["reward"]
        if entries.size > 1:
            await asyncio.to_thread(
                lambda: dist.all_reduce(scores, group=entries.control_group)
            )
        advantages = _advantages(scores.unflatten(0, (self.prompts, self.candidates)))
        ranked = [
            row | {"advantage": float(adv)}
            for row, adv in zip(
                rows, advantages[entries.rank :: entries.size], strict=False
            )
        ]
        if entries.rank == 0:
            logger.info(
                "batch %d  sampled at update %d  reward %.6g",
                step,
                rows[0]["policy_version"],
                float(scores.mean()),
            )
        width = self.micro_batch * entries.size
        rounds = (self.batch + width - 1) // width

        async def microbatches() -> AsyncIterator[Microbatch]:
            group = self.dynamics.dit.get().shard_group
            for start in range(0, rounds * self.micro_batch, self.micro_batch):
                chunk = ranked[start : start + self.micro_batch]
                if not chunk and (group is None or group.rank() == 0):
                    yield Microbatch([rows[0] | {"advantage": 0.0}], padding=True)
                else:
                    yield Microbatch(chunk)

        update = Update(
            microbatches(), self.seed, step, entries.size / self.batch, rounds
        )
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
            candidates=self.candidates,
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
                rows = await self.score(await self.sample(reader, step, step))
            yield rows


@entry_registry.register("lookahead")
class LookaheadRollouts(BaseRollouts):
    """Fixed placement. Only scoring may overlap the optimizer update."""

    type: Literal["lookahead"] = "lookahead"

    async def batches(
        self, reader: Reader, start: int, tasks: asyncio.TaskGroup
    ) -> AsyncIterator[list[Row]]:
        pending = None
        for step in range(start, self.steps):
            # All updates to the shared policy must finish before sampling.
            await current().world.entries.barrier()
            version = start if pending is None else step - 1
            rows = await self.sample(reader, step, version)
            scoring = tasks.create_task(self.score(rows))
            if pending is not None:
                # The score reduction in update also ensures that all entries
                # have finished reading the policy for the next batch.
                yield await pending
            pending = scoring
        if pending is not None:
            yield await pending
