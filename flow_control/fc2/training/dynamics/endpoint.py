"""Endpoint training: re-noise each rollout endpoint and score the velocities
there with an objective."""

from functools import partial
from typing import Literal

import torch

from flow_control.fc2.models import DiT, Sampling
from flow_control.fc2.rollouts import rollout_seed
from flow_control.fc2.runtime import Row, upload
from flow_control.fc2.samplers import Prediction, Sampler
from flow_control.fc2.samplers.predictions.model import ModelPrediction

from ..objectives.base import Objective
from ..update import LossOutput, Update
from ..weighting.draw import TrainTimesteps
from .base import BaseRolloutDynamics, draw_posteriors, rollout_dynamics_registry


@rollout_dynamics_registry.register("endpoint")
class EndpointDynamics(BaseRolloutDynamics):
    """Sampling can run on any rank that hosts the policy. Only the endpoint
    and the sigmas its samplers executed come back."""

    type: Literal["endpoint"] = "endpoint"
    objective: Objective
    train_timesteps: TrainTimesteps
    train_predictor: Prediction = ModelPrediction()
    """Evaluates the current and every auxiliary velocity."""
    posterior_fields: tuple[str, ...] = ("clean_latents",)
    """Fields that may hold a stored `[2, ...]` (mean, std) posterior. Every
    training row draws them with `draw_posteriors`, keyed by the seed, the
    prompt batch, the candidate and the field; drawn fields pass through."""

    def validate_policy(self, policy: DiT) -> None:
        super().validate_policy(policy)
        policy.resolve(self.objective.rollout_variant())
        for name in self.objective.required_variants():
            policy.resolve(name)

    async def sample(
        self, row: Row, seed: int, sampler: Sampler, variant: str | None
    ) -> Row:
        sample = Sampling(
            dit=self.dit,
            sampler=sampler,
            variant=variant or self.objective.rollout_variant(),
        )
        sde_seed = rollout_seed(seed, 0, row["key"], "sde")
        endpoint = await sample(row | {"sampling_seed": sde_seed})
        return row.without("noisy_latents") | {
            "clean_latents": endpoint["latents"],
            "sigmas": endpoint["sigmas"],
        }

    def expand(self, row: Row, generator: torch.Generator) -> list[Row]:
        sigmas = self.train_timesteps.draw(row["sigmas"], generator)
        seeds = torch.randint(2**62, (len(sigmas),), generator=generator).tolist()
        return [
            row | {"sigma": sigma, "noise_seed": seed}
            for sigma, seed in zip(sigmas, seeds, strict=True)
        ]

    def point(self, row: Row, model: DiT, batch: Update) -> Row:
        """The endpoint re-noised at the row's sigma, in fp32 beside the weights."""
        row = draw_posteriors(row, self.posterior_fields, batch.seed, batch.epoch)
        x0 = upload(row["clean_latents"], model.device).float()
        noise = torch.randn(
            x0.shape,
            device=x0.device,
            generator=torch.Generator(x0.device).manual_seed(row["noise_seed"]),
            dtype=torch.float32,
        )
        t = row["sigma"]
        fields = model.condition_keys | self.train_predictor.extra_inputs
        return (
            row
            | row.pick(*fields).to(model.device)
            | {
                "clean_latents": x0,
                "noise": noise,
                "noisy_latents": (1 - t) * x0 + t * noise,
            }
        )

    async def loss(self, row: Row, batch: Update) -> LossOutput:
        model = self.dit.get()
        point = self.point(row, model, batch) | {"state": batch.state}
        # A leaf without a variant of its own follows the one bound here.
        aux = {
            name: await self.train_predictor.start(
                partial(model.velocity, variant=name)
            )(point)
            for name in self.objective.required_variants()
        }
        predict = self.train_predictor.start(partial(model.velocity, grad=True))
        return self.objective.compute(point, await predict(point), aux)
