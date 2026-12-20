"""Flow-GRPO: replay every stochastic step of a locally recorded trajectory."""

from functools import partial
from typing import Literal

import torch
from pydantic import Field, NonNegativeFloat, PositiveFloat

from flow_control.fc2.models import DiT, Sampling
from flow_control.fc2.rollouts import rollout_seed
from flow_control.fc2.runtime import Row
from flow_control.fc2.samplers import Prediction, Replay, Sampler
from flow_control.fc2.samplers.predictions.model import ModelPrediction
from flow_control.fc2.samplers.transitions.base import GaussianTransition

from ..update import LossOutput, Update
from .base import BaseRolloutDynamics, rollout_dynamics_registry


@rollout_dynamics_registry.register("grpo")
class GrpoDynamics(BaseRolloutDynamics):
    type: Literal["grpo"] = "grpo"
    train_predictor: Prediction = ModelPrediction()
    """Evaluates the policy and the reference at each replayed step."""
    variant: str = "default"
    ref: str = "base"
    kl_beta: NonNegativeFloat = 0.0
    clip_range: float = Field(default=0.0001, gt=0, lt=1)
    adv_clip_max: PositiveFloat = 5.0

    def validate_policy(self, policy: DiT) -> None:
        super().validate_policy(policy)
        policy.resolve(self.variant)
        if self.kl_beta:
            policy.resolve(self.ref)

    async def sample(
        self, row: Row, seed: int, sampler: Sampler, variant: str | None
    ) -> Row:
        model = self.dit.get()
        sample = Sampling(
            dit=self.dit, sampler=sampler, variant=variant or self.variant
        )
        sde_seed = rollout_seed(seed, 0, row["key"], "sde")
        (inputs,) = sample.project(row | {"sampling_seed": sde_seed})
        replayed = row.pick(*self.train_predictor.extra_inputs)
        local = row | replayed.to(model.device) | inputs.to(model.device)
        # The recorded steps hold tensors and the transition that drew them,
        # so the trajectory runs on this rank and stays here.
        replay = Replay()
        state = await sample.run(local | {"replay": replay})
        if not replay.steps:
            raise ValueError(
                "GRPO replays stochastic steps, but the sampler recorded none. "
                "Give its transition eta > 0 and at least two steps."
            )
        return local.without("noisy_latents", "sampling_seed") | {
            "clean_latents": state["noisy_latents"],
            "replay": replay,
        }

    def expand(self, row: Row, generator: torch.Generator) -> list[Row]:
        candidate = row.without("replay")
        return [candidate | step for step in row["replay"].steps]

    async def loss(self, row: Row, batch: Update) -> LossOutput:
        model = self.dit.get()
        # The training predictor starts fresh at each recorded step. Its leaf
        # uses the current policy even if the rollout used an older variant.
        transition: GaussianTransition = row["transition"]
        predict = self.train_predictor.start(partial(model.velocity, grad=True))
        dist = transition.distribution(row, await predict(row))
        log_prob = transition.log_prob(dist, row["next_latents"])
        ratio = torch.exp(log_prob - row["log_prob"])
        advantage = max(-self.adv_clip_max, min(self.adv_clip_max, row["advantage"]))
        clipped = ratio.clamp(1 - self.clip_range, 1 + self.clip_range)
        loss = torch.maximum(-advantage * ratio, -advantage * clipped)
        if self.kl_beta:
            ref = self.train_predictor.start(partial(model.velocity, variant=self.ref))
            target = transition.distribution(row, await ref(row))
            kl = (dist.mean - target.mean).square().mean() / (
                2 * dist.diffusion.square()
            )
            loss = loss + self.kl_beta * kl
        return LossOutput(loss)
