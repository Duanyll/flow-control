"""Local Flow-GRPO. Only stochastic Euler transitions produce replay points."""

import asyncio
from functools import partial
from typing import Literal

import torch
from pydantic import Field, NonNegativeFloat, PositiveFloat
from torch import Tensor

from flow_control.fc2.models import DiT
from flow_control.fc2.runtime import Row
from flow_control.fc2.samplers import GridSampler, ModelPrediction, Prediction
from flow_control.fc2.samplers.sde import SdeEulerTransition

from .rollout_base import BaseRolloutDynamics, rollout_dynamics_registry, rollout_seed
from .update import Update, optimize


@rollout_dynamics_registry.register("grpo")
class GrpoDynamics(BaseRolloutDynamics):
    type: Literal["grpo"] = "grpo"
    sampler: GridSampler = GridSampler(transition=SdeEulerTransition())
    prediction: Prediction = ModelPrediction()
    variant: str = "default"
    ref: str = "base"
    kl_beta: NonNegativeFloat = 0.0
    clip_range: float = Field(default=0.0001, gt=0, lt=1)
    adv_clip_max: PositiveFloat = 5.0

    @property
    def transition(self) -> SdeEulerTransition:
        transition = self.sampler.transition
        if not isinstance(transition, SdeEulerTransition) or self.sampler.steps < 2:
            raise ValueError(
                "GRPO needs an sde_euler transition and at least two steps"
            )
        return transition

    def validate_policy(self, policy: DiT) -> None:
        super().validate_policy(policy)
        _ = self.transition
        policy.resolve(self.variant)
        if self.kl_beta:
            policy.resolve(self.ref)

    async def sample(self, row: Row, seed: int) -> Row:
        model = self.dit.get()
        device = model.device
        fields = (
            model.condition_keys
            | self.sampler.extra_inputs
            | self.prediction.extra_inputs
            | {"noisy_latents"}
        )
        local = row | row.pick(*fields).to(device)
        points: list[Row] = []
        rng = torch.Generator(device).manual_seed(
            rollout_seed(seed, 0, row["key"], "sde")
        )
        step = self.transition.start(
            partial(model.velocity, variant=self.variant), generator=rng, record=points
        )
        clean = await self.sampler.integrate(local, step)
        if not points:
            raise ValueError("GRPO grid contains no stochastic interval")
        return local | {"clean_latents": clean, "trajectory": points}

    async def replay(self, model: DiT, row: Row) -> Tensor:
        # The training predictor starts fresh at each recorded point. Its leaf
        # uses the current policy even if the rollout used an older variant.
        losses = []
        for saved in row["trajectory"]:
            point = row.without("trajectory") | saved
            predict = self.prediction.start(partial(model.velocity, grad=True))
            dist = self.transition.distribution(point, await predict(point))
            log_prob = dist.log_prob(saved["next_latents"])
            ratio = torch.exp(log_prob - saved["log_prob"])
            advantage = max(
                -self.adv_clip_max, min(self.adv_clip_max, row["advantage"])
            )
            clipped = ratio.clamp(1 - self.clip_range, 1 + self.clip_range)
            loss = torch.maximum(-advantage * ratio, -advantage * clipped)
            if self.kl_beta:
                ref = self.prediction.start(partial(model.velocity, variant=self.ref))
                target = self.transition.distribution(point, await ref(point))
                kl = (dist.mean - target.mean).square().mean() / (
                    2 * dist.diffusion.square()
                )
                loss = loss + self.kl_beta * kl
            losses.append(loss)
        return torch.stack(losses).mean()

    async def update(self, batch: Update) -> float:
        model = self.dit.get()

        async def loss_sum(rows: list[Row]) -> Tensor:
            async with asyncio.TaskGroup() as tasks:
                jobs = [tasks.create_task(self.replay(model, row)) for row in rows]
            return torch.stack([job.result() for job in jobs]).sum()

        return await optimize(model, batch, loss_sum)
