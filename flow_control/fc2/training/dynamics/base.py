"""The policy supplies sampling and losses. The entry chooses their schedule."""

from abc import ABC, abstractmethod
from functools import partial
from typing import Annotated, Any

import torch
from pydantic import SerializeAsAny

from flow_control.fc2.models import DiT
from flow_control.fc2.runtime import ActorName, Config, Row
from flow_control.fc2.samplers import Sampler
from flow_control.utils.registry import Registry, RegistryUnion

from ..update import LossOutput, Update, optimize


class BaseDynamics(Config, ABC):
    dit: ActorName[DiT]

    @abstractmethod
    async def loss(self, row: Row, batch: Update) -> LossOutput:
        """The loss of one training row, with its graph on this rank.

        Draw from generators keyed by `batch.seed`, `batch.epoch` and the row,
        so a value depends on neither batching nor restarts. A row's
        `loss_weight` is applied by the update.
        """

    async def update(self, batch: Update) -> dict[str, float]:
        """Apply one optimizer step. Returns the global `loss` and the mean of
        each metric `loss` reported."""
        return await optimize(self.dit.get(), batch, partial(self.loss, batch=batch))


class BaseRolloutDynamics(BaseDynamics):
    def validate_policy(self, policy: DiT) -> None:
        if policy.learn is None:
            raise ValueError(
                f"Rollout training requires 'learn' on actor {self.dit.name!r}"
            )

    @abstractmethod
    async def sample(
        self, row: Row, seed: int, sampler: Sampler, variant: str | None
    ) -> Row:
        """Add clean_latents and any replay fields to a prepared candidate.

        row includes noisy_latents, key (unique within the batch), prompt_key
        and policy_version (completed updates at sampling). Each algorithm
        chooses whether to delegate generation or record its trajectory locally.
        """

    def expand(self, row: Row, generator: torch.Generator) -> list[Row]:
        """The training rows one ranked candidate yields in one pass, at least
        one. `row` has a scalar `advantage`. `generator` is a CPU generator
        keyed by the pass and the candidate. Keep large draws as seeds in the
        rows and materialize them in `loss`."""
        return [row]

    def initial_state(self) -> dict[str, Any]:
        """What this algorithm carries between prompt batches, as JSON values.

        The entry keeps it in a local variable, hands it to every update of a
        batch as `Update.state` and saves it with the committed step.
        """
        return {}

    async def finish(
        self, rows: list[Row], batch: Update
    ) -> tuple[dict[str, Any], dict[str, float]]:
        """The state for the next prompt batch and metrics of this one.

        Every entry calls this after the last update on `rows` and before the
        policy's epoch update, so it may use entry exchanges. Both results must
        be the same on every entry. The metrics are reported with the batch's
        last update.
        """
        return dict(batch.state), {}


rollout_dynamics_registry = Registry("fc2.rollout_dynamics", base=BaseRolloutDynamics)
RolloutDynamics = SerializeAsAny[
    Annotated[BaseRolloutDynamics, RegistryUnion(rollout_dynamics_registry, "type")]
]
