"""The policy supplies sampling and updates. The entry chooses their schedule."""

import hashlib
from abc import ABC, abstractmethod
from typing import Annotated

from pydantic import SerializeAsAny

from flow_control.fc2.models import DiT
from flow_control.fc2.runtime import ActorName, Config, Row
from flow_control.utils.registry import Registry, RegistryUnion

from .update import Update


def rollout_seed(seed: int, step: int, key: str, purpose: str) -> int:
    """Replaying a prompt batch uses the same noise for each candidate."""
    identity = f"{seed}:{step}:{purpose}:{key}".encode()
    return int.from_bytes(hashlib.sha256(identity).digest()[:8], "little")


class BaseRolloutDynamics(Config, ABC):
    dit: ActorName[DiT]

    def validate_policy(self, policy: DiT) -> None:
        if policy.learn is None:
            raise ValueError(
                f"Rollout training requires 'learn' on actor {self.dit.name!r}"
            )

    @abstractmethod
    async def sample(self, row: Row, seed: int) -> Row:
        """Add clean_latents and any replay fields to a prepared candidate.

        row includes noisy_latents, key (unique within the batch), prompt_key
        and policy_version (completed updates at sampling). Each algorithm
        chooses whether to delegate generation or record its trajectory locally.
        """

    @abstractmethod
    async def update(self, batch: Update) -> float:
        """Apply one optimizer step. Rows include a scalar advantage.

        batch.epoch is the zero-based index of the prompt batch being trained.
        """


rollout_dynamics_registry = Registry("fc2.rollout_dynamics", base=BaseRolloutDynamics)
RolloutDynamics = SerializeAsAny[
    Annotated[BaseRolloutDynamics, RegistryUnion(rollout_dynamics_registry, "type")]
]
