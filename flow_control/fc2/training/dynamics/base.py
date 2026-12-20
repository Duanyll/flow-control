"""The policy supplies sampling and losses. The entry chooses their schedule."""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from functools import partial
from typing import Annotated, Any

import torch
from pydantic import SerializeAsAny
from torch import Tensor

from flow_control.fc2.models import DiT
from flow_control.fc2.models.latents import sample_posteriors
from flow_control.fc2.rollouts import rollout_seed
from flow_control.fc2.runtime import ActorName, Config, Row
from flow_control.fc2.samplers import Sampler
from flow_control.utils.registry import Registry, RegistryUnion

from ..update import LossOutput, Update, optimize


def draw_posteriors(row: Row, fields: Iterable[str], seed: int, epoch: int) -> Row:
    """Draw every stored `[2, ...]` posterior among `fields` for one use of `row`.

    Each field has its own generator, keyed by the seed, the epoch (the prompt
    batch of a rollout), the row's key and the field, on the device of its
    tensors. A draw therefore depends on neither the other fields nor on
    batching or restarts.
    """
    for name in fields:
        value = row.get(name)
        first = value[0] if isinstance(value, tuple) and value else value
        if isinstance(first, Tensor):
            identity = rollout_seed(seed, epoch, row["key"], "posterior", name)
            generator = torch.Generator(first.device).manual_seed(identity)
            row = sample_posteriors(row, (name,), generator)
    return row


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

    def validate_validation_variants(
        self, policy: DiT, variants: tuple[str, ...]
    ) -> None:
        """Check the variants of `policy` that the entry's validation draws.
        Runs before anything loads, after `validate_policy`."""

    @abstractmethod
    async def sample(
        self, row: Row, seed: int, sampler: Sampler, variant: str | None
    ) -> Row:
        """Add clean_latents and any replay fields to a prepared candidate.

        row includes noisy_latents, key (unique within the batch), prompt_key
        and policy_version (prompt batches trained on before sampling). Each
        algorithm chooses whether to delegate generation or record its
        trajectory locally.
        """

    def expand(self, row: Row, generator: torch.Generator) -> list[Row]:
        """The training rows one ranked candidate yields in one pass over its
        prompt batch, in the order they train. `row` has a scalar `advantage`.
        `generator` is a CPU generator keyed by the batch, the pass and the
        candidate. Keep large draws as seeds in the rows and materialize them
        in `loss`.

        A candidate with `loss_weight` 0 expands too: its rows are never
        forwarded but hold their place in the order and count in the
        denominator of their update. The update applies the candidate's full
        `loss_weight` to each row.
        """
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

        Every entry calls this once per prompt batch, after `batch`, the last
        update on `rows`, and before the policy's epoch update, so it may use
        entry exchanges. `rows` are this entry's ranked candidates, zero-weight
        ones included. Both results must be the same on every entry. The
        metrics are reported with the batch's last update.
        """
        return dict(batch.state), {}


rollout_dynamics_registry = Registry("fc2.rollout_dynamics", base=BaseRolloutDynamics)
RolloutDynamics = SerializeAsAny[
    Annotated[BaseRolloutDynamics, RegistryUnion(rollout_dynamics_registry, "type")]
]
