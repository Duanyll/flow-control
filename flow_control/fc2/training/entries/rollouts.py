"""One prompt batch per step, trained in one or more optimizer updates. Sampling
and scoring can run on other actors.

Two counters run side by side. The step counts prompt batches: `steps`, the
committed step of a checkpoint, `policy_version` and `Validation.every`. The
log step of every event counts completed optimizer updates.
"""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from functools import partial
from typing import Any

from pydantic import PositiveInt

from flow_control.fc2.data import Plan, Reader, Source
from flow_control.fc2.data.plans.auto import AutoPlan
from flow_control.fc2.data.plans.base import PLAN_VERSION
from flow_control.fc2.models import DiT
from flow_control.fc2.observability import events
from flow_control.fc2.observability.run import Run, observed
from flow_control.fc2.processors import Processor
from flow_control.fc2.rollouts import RolloutProgram, rollout_seed
from flow_control.fc2.runtime import Actor, Entry, Row, current, for_each
from flow_control.fc2.samplers import Sampler

from ..checkpoint import Checkpoint, saves
from ..dynamics.base import RolloutDynamics, draw_posteriors
from ..metrics import report_ranking, report_update
from ..plan import rollout_update
from ..prompts import PromptSampling, check_prompts, prompt_indices
from ..ranking import rank_rows
from ..validation import Validation

type Pending = list[asyncio.Task[list[Row]]]
type Launch = Callable[[int, int], Awaitable[Pending]]


class BaseRollouts(Entry, ABC):
    data: Source
    processor: Processor
    dynamics: RolloutDynamics
    rollout: RolloutProgram
    steps: PositiveInt
    """Prompt batches to train on."""
    prompts: PositiveInt = 1
    prompt_sampling: PromptSampling = "chunked"
    plan: Plan = AutoPlan()
    """The order of each pass over the prompts that `chunked` reads."""
    train_batch_size: PositiveInt = 4
    """Training rows per optimizer update, counted over all entries. The last
    update of a pass over a prompt batch takes the rows that are left."""
    num_inner_epochs: PositiveInt = 1
    """Passes over each prompt batch. Every pass reorders the candidates and
    expands them again, so an endpoint objective draws fresh timesteps."""
    micro_batch: PositiveInt = 1
    """Training rows sharing one backward on each entry."""
    concurrency: PositiveInt = 4
    max_in_flight: PositiveInt | None = None
    """Unfinished prompt programs an entry admits, scoring included. None
    takes `default_in_flight`."""
    seed: int = 0
    checkpoint: Checkpoint | None = None
    validation: Validation | None = None
    run: Run | None = None

    def validate_actors(self, actors: Mapping[str, Actor]) -> None:
        policy = self.dynamics.dit.resolve(actors)
        self.dynamics.validate_policy(policy)
        validation = self.validation
        # The dynamics judges only what validation draws from its own policy.
        if validation is None or validation.sampling.dit.name != self.dynamics.dit.name:
            return
        variants = validation.variants or (validation.sampling.variant,)
        self.dynamics.validate_validation_variants(policy, variants)

    @property
    def default_in_flight(self) -> int:
        """`concurrency` programs that sample and as many that score."""
        return 2 * self.concurrency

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
        indices = await prompt_indices(
            self.prompt_sampling, self.plan, reader, self.prompts, step, self.seed
        )

        async def generate(prompt_id: int, sampled: asyncio.Event) -> list[Row]:
            prompt = await reader.get(indices[prompt_id])
            key = prompt["key"]
            # A cached row may store posteriors. Each batch that reads it
            # draws its own latents.
            prompt = draw_posteriors(
                prompt, self.processor.posterior_fields, self.seed, step
            )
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

    async def update(
        self, rows: list[Row], step: int, updates: int, state: Mapping[str, Any]
    ) -> tuple[int, float | None, Mapping[str, Any]]:
        """Train on the scored prompt batch `step`, `updates` optimizer updates
        into the run. Returns the update count after it, the loss of its last
        update and the state the dynamics carries to the next batch."""
        ranking = await rank_rows(self.rollout, rows)
        report_ranking(self.rollout, ranking, step, updates)
        batch_updates = rollout_update(
            self.dynamics,
            ranking,
            seed=self.seed,
            step=step,
            train_batch_size=self.train_batch_size,
            num_inner_epochs=self.num_inner_epochs,
            micro_batch=self.micro_batch,
            state=state,
        )
        loss = None
        async for update in batch_updates:
            metrics = await self.dynamics.update(update)
            updates += 1
            if update.last:
                state, finished = await self.dynamics.finish(ranking.rows, update)
                metrics = {**metrics, **finished}
            report_update(step + 1, self.steps, metrics, updates)
            loss = metrics["loss"]
        return updates, loss, state

    @observed
    async def main(self) -> float | None:
        policy = self.dynamics.dit.get()
        policy.check_training_mesh()
        if self.checkpoint:
            self.checkpoint.check_path()
        async with self.data.open() as reader:
            check_prompts(
                self.prompt_sampling,
                self.plan,
                reader,
                self.prompts,
                current().world.entries.size,
            )
            if not self.data.prepared:
                reader = reader.map(self.processor.prepare_inference_row)
            return await self._run(reader, policy)

    async def _run(self, reader: Reader, policy: DiT) -> float | None:
        plan = dict(
            size=len(reader),
            prompts=self.prompts,
            order=rollout_seed(
                0, PLAN_VERSION, self.prompt_sampling, self.plan.model_dump_json()
            ),
            rollout=rollout_seed(0, self.rollout.model_dump_json()),
            seed=self.seed,
        )
        checkpoint = self.checkpoint
        step = updates = 0
        state: Mapping[str, Any] = self.dynamics.initial_state()
        if checkpoint and checkpoint.resume:
            # The update count is saved beside the step, so that a resumed run
            # continues the log axis.
            step, saved = await checkpoint.restore(policy, plan)
            updates = saved.get("updates", 0)
            state = {**state, **saved.get("dynamics", {})}
        validation = self.validation
        if validation is not None:
            await validation.run(step, start=True, reward=self.rollout.scorers)
        loss = None
        # Resume re-samples from the committed step. Pending scores and
        # prefetched candidates live only for the duration of this entry.
        async with (
            saves(checkpoint, policy, plan, self.steps) as save,
            asyncio.TaskGroup() as tasks,
        ):
            capacity = asyncio.Semaphore(self.max_in_flight or self.default_in_flight)
            launch = partial(self.start, reader, tasks, capacity)
            async for rows in self.batches(step, launch):
                await events.step(updates)
                updates, loss, state = await self.update(rows, step, updates, state)
                del rows
                await policy.update_epoch()
                step += 1
                await save(step, {"updates": updates, "dynamics": state})
                if validation is not None:
                    await validation.run(step, reward=self.rollout.scorers)
        return loss
