"""One prompt batch per step, trained in one or more optimizer updates. Sampling
and scoring can run on other actors.

Two counters run side by side. The step counts prompt batches: `steps`, the
committed step of a checkpoint, `policy_version` and `Validation.every`. The
log step of every event counts completed optimizer updates.
"""

import asyncio
import json
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Self

from pydantic import PositiveInt, model_validator

from flow_control.fc2.data import Plan, Reader, Source
from flow_control.fc2.data.plans.auto import AutoPlan
from flow_control.fc2.data.plans.base import PLAN_VERSION
from flow_control.fc2.models import DiT
from flow_control.fc2.observability import events
from flow_control.fc2.observability.run import Run, current_run, observed
from flow_control.fc2.processors import Processor
from flow_control.fc2.rewards import reward_requests
from flow_control.fc2.rewards.profile import RewardProfile
from flow_control.fc2.rollouts import RolloutProgram, rollout_seed
from flow_control.fc2.runtime import Actor, Entry, Row, current, for_each
from flow_control.fc2.samplers import Sampler

from ..checkpoint import Checkpoint, saves
from ..dynamics.base import RolloutDynamics, draw_posteriors
from ..metrics import report_ranking, report_update, rollout_records, timing_metrics
from ..plan import rollout_update
from ..prompts import PromptSampling, check_prompts, prompt_indices
from ..ranking import Ranking, rank_rows
from ..update import Microbatch
from ..validation import Validation


@dataclass(eq=False)
class Pending:
    """A prompt batch this entry launched."""

    groups: list[asyncio.Task[list[Row]]]
    """Its local prompt programs, in prompt order."""
    profile: RewardProfile = field(default_factory=RewardProfile)
    """Stamps the reward requests of those programs."""
    timings: dict[str, float] = field(default_factory=dict)
    """This rank's measurements of the batch: its launch, then the wait for
    its rewards."""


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
    rollout_dump: bool = False
    """Also write the rows of each prompt batch (key, raw and normalized
    components, weights, combined reward, advantage, loss weight) as JSON
    lines to `rollout_rows/step_XXXXXXX.jsonl` in the run directory, named by
    the log step, from entry rank 0."""
    profile_dump: bool = False
    """Also write each entry's reward request stamps of each prompt batch to
    `reward_profiles/epochXXXXX_rank<r>.json` in the run directory, named by
    the batch, for plots of the requests in flight. `profile/reward/*` logs
    their summary."""

    @model_validator(mode="after")
    def check_dumps(self) -> Self:
        if (self.rollout_dump or self.profile_dump) and self.run is None:
            raise ValueError(
                "rollout_dump and profile_dump write into the run directory; "
                "declare `run` on the entry"
            )
        return self

    @model_validator(mode="after")
    def check_validation_scorer(self) -> Self:
        """`validation.reward` defaults to the program's scorers, which must
        then exist."""
        validation = self.validation
        if validation is None or not validation.log_rewards:
            return self
        if validation.reward is None and not self.rollout.scorers:
            program = getattr(self.rollout, "type", type(self.rollout).__name__)
            raise ValueError(
                "validation.reward defaults to rollout.reward, but the "
                f"{program!r} program has no scorers; set "
                "validation.reward to a scorer list, or to false to validate "
                "without rewards."
            )
        return self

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
        started = time.perf_counter()
        entries = current().world.entries
        groups: dict[int, asyncio.Task[list[Row]]] = {}
        profile = RewardProfile()
        drawn = 0
        indices = await prompt_indices(
            self.prompt_sampling, self.plan, reader, self.prompts, step, self.seed
        )

        async def generate(prompt_id: int, sampled: asyncio.Event) -> list[Row]:
            # The program's task has its own context: the profile stamps the
            # requests of this batch's programs only.
            reward_requests.set(profile)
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
                nonlocal drawn
                candidate = self.processor.initialize_latents(row, seed) | {
                    "prompt_key": key,
                    "key": f"{key}:{prompt_id}:{seed}",
                    "sample_seed": seed,
                    "policy_version": version,
                }
                result = await self.dynamics.sample(candidate, seed, sampler, variant)
                drawn += 1
                return result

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
        elapsed = time.perf_counter() - started
        timings = timing_metrics("Rollout", elapsed, drawn, "profile/rollout")
        return Pending([groups[i] for i in slots], profile, timings)

    @staticmethod
    async def finish(pending: Pending) -> list[Row]:
        """The scored rows of a launched batch. Times the wait for them."""
        started = time.perf_counter()
        rows = [row for group in pending.groups for row in await group]
        waited = time.perf_counter() - started
        pending.timings["profile/reward/wait_at_train_s"] = waited
        return rows

    async def update(
        self,
        rows: list[Row],
        step: int,
        updates: int,
        state: Mapping[str, Any],
        pending: Pending,
    ) -> tuple[int, float | None, Mapping[str, Any]]:
        """Train on the scored prompt batch `step`, `updates` optimizer updates
        into the run. `pending` is the launch `rows` come from. Returns the
        update count after it, the loss of its last update and the state the
        dynamics carries to the next batch."""
        ranking = await rank_rows(self.rollout, rows, pending.profile.local_payload())
        report_ranking(self.rollout, ranking, step, updates, pending.timings)
        await self.dump(pending, ranking, step, updates)
        started = time.perf_counter()
        trained = 0

        async def counted(
            micro_batches: AsyncIterator[Microbatch],
        ) -> AsyncIterator[Microbatch]:
            # The training rows this entry forwards.
            nonlocal trained
            async for micro in micro_batches:
                trained += 0 if micro.padding else len(micro.rows)
                yield micro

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
            metrics = await self.dynamics.update(
                replace(update, rows=counted(update.rows))
            )
            updates += 1
            timings = None
            if update.last:
                state, finished = await self.dynamics.finish(ranking.rows, update)
                metrics = {**metrics, **finished}
                elapsed = time.perf_counter() - started
                timings = timing_metrics("Training", elapsed, trained, "profile/train")
            report_update(step + 1, self.steps, metrics, updates, timings)
            loss = metrics["loss"]
        return updates, loss, state

    async def dump(
        self, pending: Pending, ranking: Ranking, step: int, log_step: int
    ) -> None:
        """Write the `rollout_dump` and `profile_dump` files of prompt batch
        `step`, ranked at `log_step`."""
        run = current_run()
        if run is None:  # `check_dumps`: no dump without a run
            return
        rank = current().world.entries.rank
        files: dict[Path, str] = {}
        if self.rollout_dump and rank == 0:
            records = rollout_records(self.rollout, ranking, log_step)
            path = run.directory / "rollout_rows" / f"step_{log_step:07d}.jsonl"
            files[path] = "".join(json.dumps(record) + "\n" for record in records)
        if self.profile_dump:
            stamps = {
                "epoch": step,
                "policy_version": min(ranking.policy_versions),
                "step": log_step,
                "wait_at_train_s": pending.timings["profile/reward/wait_at_train_s"],
                **pending.profile.timestamps(),
            }
            path = (
                run.directory / "reward_profiles" / f"epoch{step:05d}_rank{rank}.json"
            )
            files[path] = json.dumps(stamps)

        def write() -> None:
            for path, text in files.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)

        if files:
            await asyncio.to_thread(write)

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
            await validation.run(
                step, start=True, reward=self.rollout.scorers, log_step=updates
            )
        loss = None
        # Resume re-samples from the committed step. Pending scores and
        # prefetched candidates live only for the duration of this entry.
        async with (
            saves(checkpoint, policy, plan, self.steps) as save,
            asyncio.TaskGroup() as tasks,
        ):
            capacity = asyncio.Semaphore(self.max_in_flight or self.default_in_flight)
            launched: dict[int, Pending] = {}

            async def launch(batch: int, version: int) -> Pending:
                launched[batch] = await self.start(
                    reader, tasks, capacity, batch, version
                )
                return launched[batch]

            async for rows in self.batches(step, launch):
                await events.step(updates)
                updates, loss, state = await self.update(
                    rows, step, updates, state, launched.pop(step)
                )
                del rows
                await policy.update_epoch()
                step += 1
                await save(step, {"updates": updates, "dynamics": state})
                if validation is not None:
                    await validation.run(
                        step, reward=self.rollout.scorers, log_step=updates
                    )
        return loss
