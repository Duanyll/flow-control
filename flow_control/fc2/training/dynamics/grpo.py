"""Flow-GRPO: replay every stochastic step of a locally recorded trajectory.

The training rows are the steps the rollout drew noise in, replayed through
`train_predictor` by the transition that drew them. The old policy is the
log-prob recorded at sampling, and the loss is the clipped policy ratio plus an
optional KL to the `ref` variant's step mean.
"""

import asyncio
from functools import partial
from typing import Any, Literal

import torch
from pydantic import Field, NonNegativeFloat, PositiveFloat
from torch import Tensor

from flow_control.fc2.models import DiT, Sampling
from flow_control.fc2.rollouts import rollout_seed
from flow_control.fc2.runtime import Row, current, host
from flow_control.fc2.samplers import Prediction, Replay, Sampler
from flow_control.fc2.samplers.predictions.model import ModelPrediction
from flow_control.fc2.samplers.transitions.base import GaussianTransition

from ..update import LossOutput, Update
from .base import BaseRolloutDynamics, rollout_dynamics_registry

REPLAYED = frozenset({"noisy_latents", "next_latents", "log_prob"})
"""The tensors of a recorded step that its replay reads."""


async def hosted(value: Any) -> Any:
    """`value` with every tensor read back to host memory, nested rows included.
    The copies of one value run concurrently."""
    if isinstance(value, Tensor):
        return await host(value)
    if isinstance(value, Row):
        values = await asyncio.gather(*map(hosted, value.values()))
        return Row(dict(zip(value.keys(), values, strict=True)))
    if isinstance(value, tuple):
        return tuple(await asyncio.gather(*map(hosted, value)))
    return value


@rollout_dynamics_registry.register("grpo")
class GrpoDynamics(BaseRolloutDynamics):
    type: Literal["grpo"] = "grpo"
    train_predictor: Prediction = ModelPrediction()
    """Evaluates the policy and the reference at each replayed step."""
    variant: str = "default"
    """Samples the rollouts. The replay trains `default`."""
    ref: str = "ref"
    """The variant whose step mean the KL term pulls towards."""
    kl_beta: NonNegativeFloat = 0.0
    clip_range: float = Field(default=0.0001, gt=0, lt=1)
    adv_clip_max: PositiveFloat = 5.0
    rollout_storage_device: Literal["cpu", "device"] = "cpu"
    """Where a candidate's recorded steps and conditions wait between sampling
    and training. `cpu` bounds accelerator memory and `loss` uploads them;
    `device` keeps them beside the policy."""

    def validate_policy(self, policy: DiT) -> None:
        super().validate_policy(policy)
        policy.resolve(self.variant)
        if self.kl_beta:
            policy.resolve(self.ref)

    async def sample(
        self, row: Row, seed: int, sampler: Sampler, variant: str | None
    ) -> Row:
        model = self.dit.get()
        try:
            current().require(model)
        except RuntimeError as error:
            raise RuntimeError(
                "GRPO records each trajectory on the entry rank that samples it, "
                f"so actor {self.dit.name!r} must be awake on every entry rank "
                f"while sampling: {error}"
            ) from None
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
            raise RuntimeError(
                "GRPO replays stochastic steps but the rollout recorded none; give "
                "rollout.sampler's transition eta > 0 and at least two steps (or "
                "an sde_window_grid with a nonempty window)."
            )
        candidate = local.without("noisy_latents", "sampling_seed") | {
            "clean_latents": state["noisy_latents"]
        }
        if self.rollout_storage_device == "cpu":
            candidate = await hosted(candidate)
            replay.steps = list(await hosted(tuple(replay.steps)))
        return candidate | {"replay": replay}

    def expand(self, row: Row, generator: torch.Generator) -> list[Row]:
        candidate = row.without("replay")
        return [candidate | step for step in row["replay"].steps]

    async def loss(self, row: Row, batch: Update) -> LossOutput:
        model = self.dit.get()
        fields = model.condition_keys | self.train_predictor.extra_inputs | REPLAYED
        point = row | row.pick(*fields).to(model.device)
        # The step's own transition replays it, so any Gaussian family works.
        # A leaf without a variant of its own trains `default`, whichever
        # variant sampled the rollout.
        transition: GaussianTransition = point["transition"]
        predict = self.train_predictor.start(partial(model.velocity, grad=True))
        dist = transition.distribution(point, await predict(point))
        log_prob = transition.log_prob(dist, point["next_latents"])
        log_ratio = log_prob - point["log_prob"]
        ratio = torch.exp(log_ratio)
        advantage = max(-self.adv_clip_max, min(self.adv_clip_max, row["advantage"]))
        clipped = ratio.clamp(1 - self.clip_range, 1 + self.clip_range)
        loss = torch.maximum(-advantage * ratio, -advantage * clipped)
        metrics = {
            "policy_loss": loss.detach(),
            "ratio_mean": ratio.detach(),
            "approx_kl": 0.5 * log_ratio.detach().square(),
            "clipfrac": ((ratio.detach() - 1).abs() > self.clip_range).float(),
        }
        if self.kl_beta:
            ref = self.train_predictor.start(partial(model.velocity, variant=self.ref))
            target = transition.distribution(point, await ref(point))
            kl = (dist.mean - target.mean).square().mean() / (
                2 * dist.diffusion.square()
            )
            loss = loss + self.kl_beta * kl
            metrics["kl_loss"] = kl.detach()
        # FC1's per-item train/loss; `loss` is the update's global loss.
        metrics["item_loss"] = loss.detach()
        return LossOutput(loss, metrics)


if __name__ == "__main__":
    # A toy DiT on one CPU rank: the steps a sampler drew noise in become the
    # training rows, on-policy they give a ratio of one, both storages train the
    # same, and a policy asleep during sampling or a sampler without noise fail
    # with their reasons.
    from typing import ClassVar, cast

    from rich import print
    from torch import nn

    from flow_control.fc2.models import (
        AliasVariant,
        DenseDiT,
        Learning,
        LoRAVariant,
        ModelLoader,
    )
    from flow_control.fc2.runtime import ActorName, Binding, Entry, Placement, Runtime
    from flow_control.fc2.samplers.trajectories.grid import GridSampler
    from flow_control.fc2.samplers.transitions.euler import EulerTransition

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def forward(self, x: Tensor) -> Tensor:
            return x + self.proj(x)

    class _Toy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.block = _Block()

        def forward(self, x: Tensor) -> Tensor:
            return self.block(x)

    class _ToyDiT(DenseDiT):
        type: Literal["toy"] = "toy"
        condition_keys: ClassVar[frozenset[str]] = frozenset({"prompt_embeds"})
        block_classes: ClassVar[tuple[str, ...]] = ("_Block",)

        def model_class(self) -> "type[nn.Module]":  # `type` is the field here
            return _Toy

        def build_model(self, loader: ModelLoader, meta: bool) -> nn.Module:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(5)
                return _Toy()

        def _layout(self, row: Row) -> tuple:
            return (id(row),)

        def _padding(self) -> Row:
            zeros = torch.zeros(1, 2, 4)
            return Row(
                image_size=(16, 32), sigma=0.5, noisy_latents=zeros, prompt_embeds=zeros
            )

        def _predict(self, rows: list[Row], x: Tensor, sigma: Tensor) -> Tensor:
            (row,) = rows
            text = row["prompt_embeds"].mean(dim=1, keepdim=True)
            return self.selected_model(x) + text * sigma

    sde = GridSampler(steps=4, transition=EulerTransition(eta=0.7))
    # `loss` draws nothing, so it reads nothing of the update.
    update = cast(Update, None)

    class _Check(Entry):
        policy: ActorName[DiT] = Binding("policy", DiT)

        async def main(self) -> None:
            rng = torch.Generator().manual_seed(1)
            row = Row(
                key="a",
                image_size=(16, 32),
                noisy_latents=torch.randn(1, 2, 4, generator=rng),
                prompt_embeds=torch.randn(1, 3, 4, generator=rng),
            )
            actor = self.policy.get()
            seeds = torch.Generator().manual_seed(0)
            grpo = GrpoDynamics(dit=self.policy, kl_beta=0.1, clip_range=0.2)
            candidate = await grpo.sample(row, 3, sde, None)
            stale = grpo.expand(candidate | {"advantage": 9.0}, seeds)
            # The first three steps draw noise; the last lands on sigma 0.
            assert [s["step_index"] for s in stale] == [0, 1, 2], stale
            # A zero-initialized LoRA is still the base: no KL before a step.
            outputs = [await grpo.loss(s, update) for s in stale]
            assert all(o.metrics["kl_loss"] == 0 for o in outputs)
            await actor.backward(torch.stack([o.loss for o in outputs]).sum())
            await actor.step()
            for output in [await grpo.loss(s, update) for s in stale]:
                assert output.metrics["approx_kl"] > 0, output.metrics

            losses = []
            for storage in ("cpu", "device"):
                grpo = GrpoDynamics(
                    dit=self.policy,
                    kl_beta=0.1,
                    clip_range=0.2,
                    rollout_storage_device=storage,
                )
                candidate = await grpo.sample(row, 3, sde, None)
                outputs = [
                    await grpo.loss(s, update)
                    for s in grpo.expand(candidate | {"advantage": 9.0}, seeds)
                ]
                for output in outputs:
                    m = output.metrics
                    # On-policy the ratio is one, so the policy term is minus
                    # the clipped advantage. The trained LoRA has left base.
                    torch.testing.assert_close(m["ratio_mean"], torch.tensor(1.0))
                    torch.testing.assert_close(m["policy_loss"], torch.tensor(-5.0))
                    assert m["clipfrac"] == 0 and m["kl_loss"] > 0, m
                    torch.testing.assert_close(
                        m["item_loss"], m["policy_loss"] + 0.1 * m["kl_loss"]
                    )
                losses.append(torch.stack([o.loss for o in outputs]).detach())
            torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)

            grpo = GrpoDynamics(dit=self.policy)
            try:
                await grpo.sample(row, 3, GridSampler(steps=4), None)
            except RuntimeError as error:
                assert "recorded none" in str(error), error
            else:
                raise AssertionError("an ODE sampler records no step to replay")
            async with current().placement("off"):
                try:
                    await grpo.sample(row, 3, sde, None)
                except RuntimeError as error:
                    assert "must be awake on every entry rank" in str(error), error
                else:
                    raise AssertionError("a sleeping policy cannot record a step")

    Runtime(
        actors={
            "policy": _ToyDiT(
                loader=ModelLoader(pretrained_model_id="toy", dtype=torch.float32),
                variants={
                    "default": LoRAVariant(rank=2, init="gaussian"),
                    "ref": AliasVariant(of="base"),
                },
                learn=Learning(),
            )
        },
        entry=_Check(),
        device="cpu",
        placements={"off": Placement({})},
    ).run()
    print("[green]grpo: replayed steps, on-policy ratio, storages, errors ok[/green]")
