"""Flow-matching updates on prepared rows, independent of how the rows were made."""

from functools import partial
from typing import Literal

import torch
from pydantic import Field

from flow_control.fc2.models import DiT
from flow_control.fc2.rollouts import rollout_seed
from flow_control.fc2.runtime import Row, upload
from flow_control.fc2.samplers import Prediction
from flow_control.fc2.samplers.predictions.model import ModelPrediction

from ..update import LossOutput, Update
from ..weighting.loss import LossWeighting, UniformLossWeighting
from ..weighting.timestep import LogitNormalTimestepWeighting, TimestepWeighting
from .base import BaseDynamics, draw_posteriors


class SFT(BaseDynamics):
    type: Literal["sft"] = "sft"
    timestep_weighting: TimestepWeighting = LogitNormalTimestepWeighting()
    loss_weighting: LossWeighting = UniformLossWeighting()
    train_predictor: Prediction = ModelPrediction()
    cfg_drop_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    """Train this share of rows on their `negative` conditions. The dropped row
    keeps `negative`, so a guided `train_predictor` still reads it."""
    posterior_fields: tuple[str, ...] = ("clean_latents",)
    """Fields that may hold a stored `[2, ...]` (mean, std) posterior. Every use
    of a row draws them with `draw_posteriors`, keyed by the seed, the epoch,
    the row's key and the field; drawn fields pass through. The steps entry
    replaces this with its processor's `posterior_fields` when it has one."""

    def point(self, row: Row, model: DiT, batch: Update) -> Row:
        """Key the draws independently of prefetch order, batch splits and resume."""
        key = row["key"]

        def rng(purpose: str, device: torch.device | str = "cpu") -> torch.Generator:
            seed = rollout_seed(batch.seed, batch.epoch, purpose, key)
            return torch.Generator(device=device).manual_seed(seed)

        row = draw_posteriors(row, self.posterior_fields, batch.seed, batch.epoch)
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


if __name__ == "__main__":
    # Posterior draws are keyed by (seed, epoch, key, field) and redrawn every
    # epoch, a [2, ...] condition among the fields is drawn too, conditioning
    # dropout swaps in the negative conditions and keeps `negative`, and the
    # keyed rng is the one `rollout_seed` gives.
    from collections.abc import AsyncIterator
    from types import SimpleNamespace
    from typing import cast

    from rich import print

    from flow_control.fc2.models.latents import sample_posteriors

    from ..update import Microbatch

    def update(epoch: int) -> Update:
        return Update(cast(AsyncIterator[Microbatch], None), 7, epoch, 1.0, 1)

    # `point` reads only the device and the condition keys of the model.
    model = cast(
        DiT,
        SimpleNamespace(
            device=torch.device("cpu"),
            condition_keys=frozenset({"prompt_embeds", "control_latents"}),
        ),
    )
    rng = torch.Generator().manual_seed(3)

    def stored() -> torch.Tensor:
        """A `[2, 4, 8]` (mean, std) posterior."""
        mean = torch.randn(1, 4, 8, generator=rng)
        return torch.cat([mean, torch.rand(1, 4, 8, generator=rng)])

    negative = Row(prompt_embeds=torch.zeros(1, 2, 8))
    row = Row(
        key="r0",
        clean_latents=stored(),
        control_latents=stored(),
        prompt_embeds=torch.ones(1, 2, 8),
        negative=negative,
    )
    fields = ("clean_latents", "control_latents")
    sft = SFT.model_validate({"dit": "policy", "posterior_fields": fields})
    points = [sft.point(row, model, update(epoch)) for epoch in (0, 0, 1)]
    for name in fields:
        seed = rollout_seed(7, 0, "r0", "posterior", name)
        draw = sample_posteriors(row, (name,), torch.Generator().manual_seed(seed))
        assert points[0][name].shape == (1, 4, 8), points[0][name].shape
        assert torch.equal(points[0][name], draw[name])
        assert torch.equal(points[0][name], points[1][name])
        assert not torch.equal(points[0][name], points[2][name])
    # Without the condition among the fields it stays the stored pair.
    plain = SFT.model_validate({"dit": "policy"}).point(row, model, update(0))
    assert torch.equal(plain["clean_latents"], points[0]["clean_latents"])
    assert plain["control_latents"] is row["control_latents"]

    # The noise and sigma come from the generators `rollout_seed` keys.
    noise = torch.randn(
        1,
        4,
        8,
        generator=torch.Generator().manual_seed(rollout_seed(7, 0, "noise", "r0")),
    )
    assert torch.equal(points[0]["noise"], noise)
    t = points[0]["sigma"]
    expected = (1 - t) * points[0]["clean_latents"] + t * noise
    assert torch.equal(points[0]["noisy_latents"], expected)

    dropped = SFT.model_validate({"dit": "policy", "cfg_drop_prob": 1.0})
    point = dropped.point(row, model, update(0))
    assert torch.equal(point["prompt_embeds"], negative["prompt_embeds"])
    assert point["negative"] is negative
    half = SFT.model_validate({"dit": "policy", "cfg_drop_prob": 0.5})
    drops = sum(
        bool(
            half.point(row | {"key": f"k{i}"}, model, update(0))["prompt_embeds"]
            .eq(0)
            .all()
        )
        for i in range(200)
    )
    assert 70 < drops < 130, drops
    try:
        dropped.point(row.without("negative"), model, update(0))
    except ValueError as error:
        assert "save_negative" in str(error)
    else:
        raise AssertionError("a row without negative must not train with dropout")
    print(
        "[green]SFT point: keyed posterior draws, noise, sigma and dropout ok[/green]"
    )
