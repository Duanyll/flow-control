"""Diffusion NFT. Each candidate trains on one re-noised rollout endpoint."""

import asyncio
from typing import Literal

import torch
from pydantic import NonNegativeFloat, PositiveFloat
from torch import Tensor

from flow_control.fc2.models import DiT, Sampling
from flow_control.fc2.rollouts import rollout_seed
from flow_control.fc2.runtime import Row, upload
from flow_control.fc2.samplers import Sampler

from .rollout_base import BaseRolloutDynamics, rollout_dynamics_registry
from .update import Update, optimize, weighted_sum
from .weighting import LogitNormalTimestep


@rollout_dynamics_registry.register("nft")
class NftDynamics(BaseRolloutDynamics):
    """Blend positive and negative reconstruction losses by prompt-relative advantage."""

    type: Literal["nft"] = "nft"
    timestep: LogitNormalTimestep = LogitNormalTimestep()
    old: str = "old"
    ref: str = "ref"
    beta: PositiveFloat = 1.0
    kl_beta: NonNegativeFloat = 0.01
    adv_clip_max: PositiveFloat = 5.0
    adv_mode: Literal["all", "positive_only", "negative_only", "binary"] = "all"

    def validate_policy(self, policy: DiT) -> None:
        super().validate_policy(policy)
        policy.resolve(self.old)
        if self.kl_beta:
            policy.resolve(self.ref)

    async def sample(
        self, row: Row, seed: int, sampler: Sampler, variant: str | None
    ) -> Row:
        sample = Sampling(dit=self.dit, sampler=sampler, variant=variant or self.old)
        sde_seed = rollout_seed(seed, 0, row["key"], "sde")
        endpoint = await sample(row | {"sampling_seed": sde_seed})
        return row.without("noisy_latents") | {"clean_latents": endpoint["latents"]}

    def point(self, row: Row, batch: Update, model: DiT) -> Row:
        def rng(purpose: str, device: torch.device | str = "cpu") -> torch.Generator:
            seed = rollout_seed(batch.seed, batch.epoch, row["key"], purpose)
            return torch.Generator(device=device).manual_seed(seed)

        t = self.timestep.sample(rng("sigma")).item()
        x0 = upload(row["clean_latents"], model.device).float()
        noise = torch.randn(
            x0.shape,
            device=x0.device,
            generator=rng("noise", x0.device),
            dtype=torch.float32,
        )
        return (
            row
            | row.pick(*model.condition_keys).to(model.device)
            | {
                "sigma": t,
                "clean_latents": x0,
                "noisy_latents": (1 - t) * x0 + t * noise,
            }
        )

    def loss(
        self, point: Row, current: Tensor, old: Tensor, ref: Tensor | None
    ) -> Tensor:
        # One row represents one candidate. Compute the adaptive L1 denominator
        # separately for each branch, without differentiating through the weight.
        def reconstruction(velocity: Tensor) -> Tensor:
            estimate = point["noisy_latents"] - point["sigma"] * velocity
            error = estimate - point["clean_latents"]
            weight = error.detach().abs().mean().clamp_min(1e-5)
            return (error.square() / weight).mean()

        beta = self.beta
        positive = reconstruction(beta * current + (1 - beta) * old)
        negative = reconstruction((1 + beta) * old - beta * current)
        adv = current.new_tensor(point["advantage"]).clamp(
            -self.adv_clip_max, self.adv_clip_max
        )
        if self.adv_mode == "positive_only":
            adv = adv.clamp_min(0)
        elif self.adv_mode == "negative_only":
            adv = adv.clamp_max(0)
        elif self.adv_mode == "binary":
            adv = adv.sign()
        r = adv / self.adv_clip_max / 2 + 0.5
        loss = self.adv_clip_max * (r * positive / beta + (1 - r) * negative / beta)
        if ref is not None:
            loss = loss + self.kl_beta * (current - ref).square().mean()
        return loss

    async def update(self, batch: Update) -> float:
        model = self.dit.get()

        async def loss(row: Row) -> Tensor:
            point = self.point(row, batch, model)
            old = await model.velocity(point, variant=self.old)
            ref = (
                await model.velocity(point, variant=self.ref) if self.kl_beta else None
            )
            current = await model.velocity(point, grad=True)
            return self.loss(point, current, old, ref)

        async def loss_sum(rows: list[Row]) -> Tensor:
            async with asyncio.TaskGroup() as tasks:
                losses = [tasks.create_task(loss(row)) for row in rows]
            return weighted_sum(rows, [job.result() for job in losses])

        return await optimize(model, batch, loss_sum)
