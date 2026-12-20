"""Flow-matching updates on prepared rows, independent of how the rows were made."""

import hashlib
from functools import partial
from typing import Literal

import torch
from pydantic import Field

from flow_control.fc2.models import DiT
from flow_control.fc2.runtime import Row, upload
from flow_control.fc2.samplers import Prediction
from flow_control.fc2.samplers.predictions.model import ModelPrediction

from ..update import LossOutput, Update
from ..weighting.loss import LossWeighting, UniformLossWeighting
from ..weighting.timestep import LogitNormalTimestepWeighting, TimestepWeighting
from .base import BaseDynamics


class SFT(BaseDynamics):
    type: Literal["sft"] = "sft"
    timestep_weighting: TimestepWeighting = LogitNormalTimestepWeighting()
    loss_weighting: LossWeighting = UniformLossWeighting()
    train_predictor: Prediction = ModelPrediction()
    cfg_drop_prob: float = Field(default=0.0, ge=0.0, le=1.0)

    def point(self, row: Row, model: DiT, batch: Update) -> Row:
        """Key the draws independently of prefetch order, batch splits and resume."""
        key = row["key"]

        def rng(purpose: str, device: torch.device | str = "cpu") -> torch.Generator:
            identity = f"{batch.seed}:{batch.epoch}:{purpose}:{key}".encode()
            seed = int.from_bytes(hashlib.sha256(identity).digest()[:8], "little")
            return torch.Generator(device=device).manual_seed(seed)

        if self.cfg_drop_prob:
            if "negative" not in row:
                raise ValueError(
                    f"cfg_drop_prob needs negative conditioning for {key!r}. Set save_negative on the processor."
                )
            if torch.rand((), generator=rng("drop")).item() < self.cfg_drop_prob:
                row = row | row["negative"]

        device = model.device
        fields = model.condition_keys | self.train_predictor.extra_inputs
        conditions = row.pick(*fields).to(device)
        clean = upload(row["clean_latents"], device).float()
        noise = torch.randn(
            clean.shape,
            dtype=torch.float32,
            device=device,
            generator=rng("noise", device),
        )
        # Sigma and loss weighting are CPU scalars. Only the model chooses its
        # forward precision. Noise, interpolation, target and loss stay in fp32.
        sigma = self.timestep_weighting.sample_timesteps(1, rng("sigma"))
        t = sigma.item()
        return (
            row
            | conditions
            | {
                "clean_latents": clean,
                "noise": noise,
                "sigma": t,
                "noisy_latents": (1 - t) * clean + t * noise,
                "sigma_weight": self.loss_weighting.get_weights(sigma).item(),
            }
        )

    async def loss(self, row: Row, batch: Update) -> LossOutput:
        model = self.dit.get()
        point = self.point(row, model, batch)
        predict = self.train_predictor.start(partial(model.velocity, grad=True))
        velocity = await predict(point)
        target = point["noise"] - point["clean_latents"]
        error = (velocity.float() - target).square().mean()
        return LossOutput(error * point["sigma_weight"])
