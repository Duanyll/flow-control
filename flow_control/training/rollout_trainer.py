"""The rollout -> advantage -> update loop shared by the RL trainers.

:class:`RolloutTrainerBase` owns everything that is method-independent: the
config surface, optimizer / scheduler, checkpoint state, the micro-update loop
and the outer epoch loop. Subclasses fill in how rollouts become train items
(:meth:`RolloutTrainerBase._build_train_plan`) and how a microbatch of items
becomes a loss (:meth:`RolloutTrainerBase._loss_batched`):
:class:`~flow_control.training.grpo.GrpoTrainer` replays the recorded rollout
steps, :class:`~flow_control.training.endpoint.EndpointTrainer` re-noises the
rollout endpoints.
"""

import io
import os
from abc import ABC, abstractmethod
from collections import deque
from typing import Any, Self

import torch
from pydantic import ConfigDict, NonNegativeInt, PrivateAttr, model_validator
from rich.progress import Progress
from torch.profiler import record_function

from flow_control.adapters import ModelAdapter
from flow_control.data import LOSS_WEIGHT
from flow_control.rewards.base import load_rewards
from flow_control.samplers import Row
from flow_control.training.rollouts import Rollout
from flow_control.utils import device as devutil
from flow_control.utils.logging import console, get_logger
from flow_control.utils.types import (
    OptimizerConfig,
    SchedulerConfig,
)

from .mixins import (
    CheckpointingMixin,
    MicrobatchTrainMixin,
    PendingRollouts,
    RolloutMixin,
    TrainingPredictionMixin,
    ValidationMixin,
    distributed_main,
)
from .mixins.base import (
    load_model_state_dict,
    load_optimizer_state_dict,
    make_optimizer,
    model_state_dict,
    optimizer_state_dict,
    optimizer_step,
)
from .mixins.microbatch import RolloutIndexedItem

logger = get_logger(__name__)


def loss_weight(row: Row) -> float:
    """The row's :data:`~flow_control.data.LOSS_WEIGHT`: 1 unless the rollout
    program excluded it (:class:`~flow_control.training.rollouts.Advantages`)."""
    return float(row.get(LOSS_WEIGHT, 1.0))


class RolloutTrainerBase[ItemT: RolloutIndexedItem](
    TrainingPredictionMixin,
    RolloutMixin,
    ValidationMixin,
    MicrobatchTrainMixin,
    CheckpointingMixin,
    ABC,
):
    """Rollout / advantage / update loop; subclasses define items and their loss."""

    model_config = ConfigDict(extra="forbid")

    # ---------------------------------- Configs --------------------------------- #
    model: ModelAdapter
    rollout: Rollout
    """The rollout program: the policy sampler, the scorers on every rollout and
    whatever else turns one prompt into its ``num_rollouts_per_prompt`` rewards."""

    seed_checkpoint_dir: str
    resume_from_dir: str | None = None

    optimizer_config: OptimizerConfig = {"class_name": "AdamW", "lr": 3e-4}
    scheduler_config: SchedulerConfig = {"class_name": "ConstantLR", "factor": 1.0}

    num_inner_epochs: int = 1
    """Passes over each epoch's rollouts. Whether a pass draws fresh train
    items or reorders the same ones is up to :meth:`_build_train_plan`."""
    rollout_lookahead: NonNegativeInt = 0
    """Batches sampled ahead of training (``N``). ``0`` is the synchronous loop:
    sample, wait for rewards, train. With ``N > 0`` epoch ``k`` samples batch
    ``k + N`` before waiting for batch ``k``'s rewards, so the reward backend
    scores one batch while the accelerator produces the next; the price is that
    every batch trains under a policy ``N`` epochs newer than the one that
    sampled it (``rollout/policy_lag``)."""
    checkpoint_rollouts: bool = False
    """Keep the scored batch the epoch is about to train on in its checkpoint
    (the rows, with their rollout latents), so the resume trains on the rows
    the run would have. Off: a resume samples that batch again (same prompts
    and noise) under the restored weights, ``N`` epochs newer than the ones
    that sampled it, and waits for its rewards. Either way the batches in
    flight at the save are dropped and sampled again under the restored
    weights. A checkpoint is written before its epoch trains, so with ``N = 1``
    these are the weights that sampled the one in flight; with ``N >= 2`` the
    older batches in flight come back sampled by newer weights."""

    clip_grad_norm: float = 1.0
    """Gradient-norm clip before each optimizer step; ``0.0`` disables it."""

    # Optimization / training loop
    train_epochs: int = 100
    validation_epochs: int = 20
    """Validation cadence in epochs; ``0`` disables periodic validation."""

    # --------------------------------- Status bar ------------------------------- #
    _status_fields: dict[str, str] = {
        "rollout/reward_mean": "R̄: {v:.3f}",
        "rollout/reward_std": "σ: {v:.3f}",
        "train/loss": "Loss: {v:.4f}",
        "val/reward_mean": "Val R̄: {v:.3f}",
    }

    # ------------------------------- Lazy state --------------------------------- #
    _optimizer: torch.optim.Optimizer
    _scheduler: Any
    _current_step: int = 0
    _current_epoch: int = 0
    _pending_rollouts: deque[PendingRollouts] = PrivateAttr(default_factory=deque)
    """Batches sampled but not yet trained on, oldest first."""
    _training_batch: PendingRollouts | None = PrivateAttr(default=None)
    """The scored batch the current epoch trains on, between its wait and its
    training step: what a checkpoint may keep."""
    _resumed_epoch: int | None = PrivateAttr(default=None)
    """The epoch the loaded checkpoint was written in, whose boundary is not
    saved again."""

    @model_validator(mode="after")
    def check_validation_scorer(self) -> Self:
        """``validation_scorer`` defaults to the program's scorers, which must
        then exist."""
        if self.validation_dataset is None or not self.validation_log_rewards:
            return self
        if self.validation_scorer is None and not self.rollout.reward:
            raise ValueError(
                f"validation_scorer defaults to rollout.reward, but the "
                f"{self.rollout.type!r} program has no scorers; set "
                "validation_scorer to a scorer list, or to false to validate "
                "without rewards."
            )
        return self

    # ------------------------------- Properties --------------------------------- #

    @property
    def transformer(self):
        return self.model.transformer

    # --------------------------------- Hooks ------------------------------------ #

    def _required_variants(self) -> frozenset[str]:
        """Auxiliary variants the loss evaluates besides the current policy."""
        return frozenset()

    @abstractmethod
    def _build_train_plan(self, rows: list[Row]) -> list[list[ItemT]]:
        """One item list per inner epoch; every rank must build equal counts."""
        ...

    @abstractmethod
    def _loss_batched(
        self, items: list[ItemT], rows: list[Row], advantages: torch.Tensor
    ) -> torch.Tensor:
        """Mean loss of one microbatch, attached to the graph; every item's loss
        is scaled by its row's :func:`loss_weight`."""
        ...

    def _check_rollouts(self, rows: list[Row]) -> None:
        """Fail fast on rollouts the trainer cannot train on."""

    # ------------------------------- Setup methods ------------------------------ #

    def make_optimizer_and_scheduler(self):
        self._optimizer, self._scheduler = make_optimizer(
            self.model, self.optimizer_config, self.scheduler_config
        )

    # ------------------------------- Checkpointing ------------------------------ #

    def state_dict(self):
        training = [self._training_batch] if self._training_batch is not None else []
        kept = training if self.checkpoint_rollouts else []
        # The batches in flight, and the training batch unless kept, are sampled
        # again on resume, so the cursor rewinds to before the oldest of them
        # took its prompts.
        dropped = ([] if kept else training) + list(self._pending_rollouts)
        return {
            "transformer": model_state_dict(self.model),
            "optimizer": optimizer_state_dict(self.model, self._optimizer),
            "cursor": (
                dropped[0].cursor_state_before if dropped else self._cursor.state_dict()
            ),
            "rollouts": self._rollouts_state(kept),
            "scheduler": self._scheduler.state_dict(),
            "current_step": self._current_step,
            "current_epoch": self._current_epoch,
            "rng": self.rng_state_dict(),
        }

    def _rollouts_state(self, batches: list[PendingRollouts]) -> dict[str, Any]:
        """The kept batch, scored, as one blob per rank: each rank holds its own
        prompts."""
        buffer = io.BytesIO()
        torch.save(
            [
                (b.epoch, b.policy_version, b.cursor_state_before, b.profile, b.wait())
                for b in batches
            ],
            buffer,
        )
        return {
            "world_size": self.world_size,
            "count": len(batches),
            str(self.rank): buffer.getvalue(),
        }

    def _load_rollouts(self, state: dict[str, Any]) -> None:
        """Restore the kept batch, scored, as the next to train on (none from a
        checkpoint saved without ``checkpoint_rollouts``)."""
        if state["count"] and state["world_size"] != self.world_size:
            raise ValueError(
                f"The checkpoint holds a scored rollout batch split over "
                f"{state['world_size']} ranks; resume it on "
                f"{state['world_size']} ranks, not {self.world_size}."
            )
        if state["count"] > max(1, self.rollout_lookahead):
            raise ValueError(
                f"The checkpoint holds {state['count']} scored rollout batches, more "
                f"than rollout_lookahead ({self.rollout_lookahead}) keeps in flight."
            )
        batches = torch.load(
            io.BytesIO(state[str(self.rank)]),
            map_location=self.rollout_storage,
            weights_only=False,  # rows hold arbitrary values
        )
        self._pending_rollouts = deque(
            PendingRollouts(
                epoch=epoch,
                policy_version=version,
                groups=None,
                cursor_state_before=cursor,
                profile=profile,
                rows=rows,
            )
            for epoch, version, cursor, profile, rows in batches
        )

    def load_state_dict(self, state_dict: dict[str, Any]):
        load_model_state_dict(self.model, state_dict["transformer"])
        load_optimizer_state_dict(self.model, self._optimizer, state_dict["optimizer"])
        if "cursor" in state_dict:
            self._cursor.load_state_dict(state_dict["cursor"])
        else:
            logger.warning(
                "Checkpoint has no prompt cursor state (written before the data "
                "rework); rollout prompts restart from the beginning of the plan."
            )
        self._scheduler.load_state_dict(state_dict["scheduler"])
        self._current_step = state_dict["current_step"]
        self._current_epoch = self._resumed_epoch = state_dict.get("current_epoch", 0)
        self._load_rollouts(state_dict["rollouts"])
        self.load_rng_state_dict(state_dict["rng"])

    # ----------------------------- Training phase ------------------------------- #

    def _optimizer_step(self):
        self.log_aggregated_metrics(
            optimizer_step(
                self.model, self._optimizer, self._scheduler, self.clip_grad_norm
            )
        )

    def _train_on_rollouts(self, rows: list[Row], advantages: torch.Tensor):
        """Training phase: update model using collected rollouts and advantages."""
        self.transformer.train()
        train_plan = self._build_train_plan(rows)
        total_items = sum(len(items) for items in train_plan)

        progress = Progress(
            *self.get_progress_columns(),
            console=console,
            transient=True,
        )
        train_task = progress.add_task("Training", total=total_items)

        with progress, record_function("phase/train"):
            for train_items in train_plan:
                for update in self.iter_micro_updates(train_items):
                    self.transformer.set_requires_gradient_sync(update.is_sync_step)
                    loss = self._loss_batched(update.items, rows, advantages)
                    self._check_finite_loss(loss, update.items)
                    (loss * update.loss_scale).backward()
                    progress.advance(train_task, advance=len(update.items))

                    if update.is_sync_step:
                        self._optimizer_step()
                        self._current_step += 1
                        self.flush_aggregated_metrics(self._current_step)

        self.log_progress_timing(progress, self._current_step, prefix="profile/train")

    # -------------------------------- Main loop --------------------------------- #

    def _validate(self) -> None:
        self.validate_variants(self.model, self._current_step, self.rollout.reward)

    def _launch_rollouts(self, epoch: int) -> None:
        """Sample batch *epoch* and queue it behind the batches already in flight."""
        self._pending_rollouts.append(self._start_rollouts(epoch))

    def _prime_rollouts(self) -> None:
        """Sample the first ``rollout_lookahead`` batches under the current
        weights. A resume starts here too, re-sampling whatever was in flight
        and not restored from the checkpoint."""
        first = self._current_epoch + len(self._pending_rollouts)
        last = min(self._current_epoch + self.rollout_lookahead, self.train_epochs)
        for epoch in range(first, last):
            self._launch_rollouts(epoch)

    def _run_epoch(self) -> None:
        """One outer epoch: top up the lookahead, wait for the oldest batch's
        rewards, checkpoint, train on it. The ``phase/*`` ranges mark the
        phases in a profiler trace."""
        epoch = self._current_epoch
        with self.profile_scope(f"epoch{epoch}", epoch=epoch):
            logger.debug(f"Epoch {epoch}: starting rollout phase...")
            # The batch after those in flight: a resume restores the one to
            # train on, so their count is not always the lookahead.
            next_batch = epoch + len(self._pending_rollouts)
            if (
                next_batch <= epoch + self.rollout_lookahead
                and next_batch < self.train_epochs
            ):
                with record_function("phase/rollout"):
                    self._launch_rollouts(next_batch)
            pending = self._pending_rollouts.popleft()
            with record_function("phase/reward_wait"):
                rows = self._finish_rollouts(pending)
            self._check_rollouts(rows)
            # The clean boundary: the weights are the previous epoch's, this
            # batch is scored, and nothing waits on the batches in flight, which
            # a resume samples again under these weights.
            self._training_batch = pending
            # Epoch 0's weights are the seed; the resumed epoch's, the checkpoint.
            if epoch not in (0, self._resumed_epoch):
                self.save_maybe(self._current_step, progress=epoch)
            advantages = self._compute_advantages(rows, step=self._current_step)

            logger.debug(f"Epoch {epoch}: starting training phase...")
            self._train_on_rollouts(rows, advantages)
            self._training_batch = None
            self.model.update_variants("epoch")

        self._current_epoch += 1

    @distributed_main
    def run(self):
        for name in {
            self._rollout_variant(),
            *self._required_variants(),
            *self.validation_variants,
        }:
            self.model.resolve(name)
        self.set_seed()
        self.resolve_run_context()
        self.init_tracker()
        self.load_transformer_from_seed(self.model, self.seed_checkpoint_dir)
        self.make_optimizer_and_scheduler()
        self.load_processor()
        self.make_rollout_cursor()
        self.make_validation_dataloader()
        self.make_runner(self.model, self.rollout_storage)
        load_rewards(self, self.device)

        os.makedirs(self.checkpoint_root, exist_ok=True)
        self.maybe_auto_resume(self.resume_from_dir)

        if self.validation_at_start:
            self._validate()

        name = self.training_type.upper()
        logger.info(
            "%s draws %d distinct prompts per epoch (%s sampling) with %d rollouts "
            "each: %d rollouts per epoch, %d per rank.",
            name,
            self.num_prompts_per_epoch,
            self.prompt_sampling,
            self.num_rollouts_per_prompt,
            self.num_prompts_per_epoch * self.num_rollouts_per_prompt,
            self.rollouts_per_rank,
        )
        logger.info(
            "%s optimization uses train_batch_size=%d, world_size=%d, "
            "grad_acc_steps=%d.",
            name,
            self.train_batch_size,
            self.world_size,
            self.grad_acc_steps,
        )

        progress = Progress(
            *self.get_progress_columns(),
            console=console,
        )
        task = progress.add_task(
            f"{name} Training", total=self.train_epochs, completed=self._current_epoch
        )

        with self.status_bar(f"{name} Training"), progress:
            self._prime_rollouts()
            while self._current_epoch < self.train_epochs:
                # The epoch's rollouts and advantages are released on return.
                self._run_epoch()
                progress.update(task, completed=self._current_epoch)
                devutil.empty_cache()

                if (
                    self.validation_epochs > 0
                    and self._current_epoch % self.validation_epochs == 0
                ):
                    self._validate()

        # The final weights have no epoch to checkpoint them in.
        self.save_maybe(
            self._current_step, progress=self._current_epoch, force_archival=True
        )
        self.save_dcp_checkpoint(self.get_checkpoint_dir(self._current_step) + "_final")
