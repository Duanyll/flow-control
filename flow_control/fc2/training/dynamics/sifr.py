"""SIFR (Stable Signed Flow Reinforcement, arXiv:2611.09175): endpoints from the
`old` policy, trained with `SifrObjective` at 24 continuous power-law timesteps
on the shift-3 grid, under a price that a controller moves once per prompt
batch.

    "policy": {"variants": {
        "default": {"type": "lora"},
        "old": {"type": "ema", "of": "default", "decay": 0.5, "every": "epoch"}}},
    "dynamics": {"type": "sifr", "dit": "policy", "price": {"type": "dual"}}

`old` is the paper's constant EMA(0.5), stepped once per prompt batch. The `S`
optimizer steps of a batch come from the entry's `train_batch_size`, which
must divide the batch's training rows. The reference does not clip gradients:
set `learn.clip_grad_norm` to 0 on the policy actor, which owns the optimizer.

The carried state is the controller's own state and `price`, what the batch at
hand trains with. `dual` needs a probe: after the batch's last update and
before the epoch EMA moves `old`, fresh timesteps and noise for the batch's
rollouts measure `drift = mean |v - v_old|^2` and `calib = mean |(noise - x0)
- v_old|^2` without gradients.
"""

from functools import partial
from typing import Any, Literal

import torch
from pydantic import Field
from torch import Tensor

from flow_control.fc2.models import DiT
from flow_control.fc2.models.variants import EmaVariant
from flow_control.fc2.rollouts import rollout_seed
from flow_control.fc2.runtime import Row, current, for_each, host

from ..objectives.price import DualPrice, Price
from ..objectives.sifr import SifrObjective
from ..update import Update
from ..weighting.draw import ContinuousTimesteps, TrainTimesteps
from ..weighting.timestep import PowerLawTimestepWeighting
from .base import rollout_dynamics_registry
from .endpoint import EndpointDynamics


@rollout_dynamics_registry.register("sifr")
class SifrDynamics(EndpointDynamics):
    type: Literal["sifr"] = "sifr"
    objective: SifrObjective = SifrObjective()
    train_timesteps: TrainTimesteps = ContinuousTimesteps(
        count=24, weighting=PowerLawTimestepWeighting(alpha=1.0, shift=3.0)
    )
    price: Price = DualPrice()
    probe_fraction: float = Field(default=1.0, gt=0, le=1)
    """Fraction of each entry's rollouts the probe evaluates, every one at a
    full set of fresh timesteps. A smaller one only cheapens the estimates."""

    def validate_policy(self, policy: DiT) -> None:
        super().validate_policy(policy)
        name = self.objective.old
        old = policy.variants.get(policy.resolve(name))
        if not (isinstance(old, EmaVariant) and old.every == "epoch"):
            raise ValueError(
                f"SIFR samples with and prices the drift to variants.{name} of "
                f"actor {self.dit.name!r}, the round-start policy: declare it as "
                "an EMA stepped once per epoch, "
                '{"type": "ema", "of": "default", "decay": 0.5, "every": "epoch"}; '
                f"got {old!r}."
            )

    def validate_validation_variants(
        self, policy: DiT, variants: tuple[str, ...]
    ) -> None:
        for name in variants:
            variant = policy.variants.get(policy.resolve(name))
            if isinstance(variant, EmaVariant) and variant.every != "epoch":
                raise ValueError(
                    f"validation variant {name!r} is an EMA stepped every "
                    f"{variant.every!r}; the SIFR protocol moves the evaluation EMA "
                    'once per epoch like the old one: set "every": "epoch".'
                )

    def initial_state(self) -> dict[str, Any]:
        state = self.price.initial_state()
        return {**state, "price": self.price.price(state, 0)}

    async def update(self, batch: Update) -> dict[str, float]:
        # Every entry sees the same two counts, so all of them raise here.
        rows, size = batch.batch_rows, batch.train_batch_size
        if rows and size and rows % size:
            raise ValueError(
                f"train_batch_size ({size}) must divide the {rows} train rows per "
                "epoch, so that each of an epoch's S optimizer steps trains on "
                "train_batch_size rows."
            )
        return await super().update(batch)

    async def probe(self, rows: list[Row], batch: Update) -> tuple[float, float]:
        """Drift and calib of the batch's rollouts under the weights as they
        are, the same two values on every entry.

        A rollout's timesteps and noise are an independent draw of what the
        updates trained it on, keyed by the batch and the rollout. An entry
        measures its own rollouts and the sums meet in one exchange.
        """
        model = self.dit.get()

        def identity(row: Row) -> int:
            return rollout_seed(batch.seed, batch.epoch, row["key"], "probe")

        # The seeded order makes the first rollouts a random subset.
        chosen = sorted(rows, key=identity)
        chosen = chosen[: max(1, int(len(rows) * self.probe_fraction))]
        items = [
            item
            for row in chosen
            for item in self.expand(row, torch.Generator().manual_seed(identity(row)))
        ]
        measured: list[Tensor] = []

        async def measure(item: Row) -> None:
            point = self.point(item, model, batch)
            predict = self.train_predictor.start(
                partial(model.velocity, variant=self.objective.old)
            )
            old = await predict(point)
            velocity = await self.train_predictor.start(model.velocity)(point)
            target = point["noise"] - point["clean_latents"]
            measured.append(
                torch.stack(
                    [
                        (velocity - old).square().mean(),
                        (target - old).square().mean(),
                    ]
                )
            )

        await for_each(measure, items, limit=model.micro_batch_size)
        local = [0.0, 0.0]
        if measured:
            local = (await host(torch.stack(measured).double().sum(0))).tolist()
        sums = await current().world.entries.gather(
            "sifr_probe", [*local, len(measured)]
        )
        drift, calib, count = (sum(column) for column in zip(*sums, strict=True))
        return drift / count, calib / count

    async def finish(
        self, rows: list[Row], batch: Update
    ) -> tuple[dict[str, Any], dict[str, float]]:
        state = dict(batch.state)
        metrics = {"price": state["price"]}
        if self.price.needs_probe():
            drift, calib = await self.probe(rows, batch)
            state = self.price.update(state, drift, calib)
            metrics |= {"probe/drift": drift, "probe/calib": calib}
            metrics |= {
                f"probe/{name}": value
                for name, value in self.price.metrics(state).items()
            }
        state["price"] = metrics["next_price"] = self.price.price(
            state, batch.epoch + 1
        )
        return state, metrics


if __name__ == "__main__":
    import asyncio
    import math
    from collections.abc import AsyncIterator, Mapping

    from rich import print

    from flow_control.fc2.runtime import Binding

    from ..objectives.price import ScheduledPrice
    from ..update import Microbatch

    async def no_rows() -> AsyncIterator[Microbatch]:
        return
        yield

    def batch(
        epoch: int, state: Mapping[str, Any], rows: int = 24, size: int = 8
    ) -> Update:
        return Update(no_rows(), 5, epoch, 1.0, 1, state, rows, size)

    policy = Binding("policy", DiT)

    # The open-loop law needs no probe: the state is the price alone, and each
    # batch hands the next one its price.
    schedule = ScheduledPrice(init=0.01, double_rounds=2.0)
    open_loop = SifrDynamics(dit=policy, price=schedule)
    state = open_loop.initial_state()
    assert state == {"price": 0.01}
    for epoch in range(3):
        state, metrics = asyncio.run(open_loop.finish([], batch(epoch, state)))
        assert metrics == {
            "price": 0.01 * 2 ** (epoch / 2),
            "next_price": 0.01 * 2 ** ((epoch + 1) / 2),
        }
        assert state == {"price": metrics["next_price"]}

    # The dual law under a probe that reports a drift of twice its budget: the
    # step saturates and the next batch's price doubles.
    class _Probed(SifrDynamics):
        async def probe(self, rows: list[Row], batch: Update) -> tuple[float, float]:
            return 2e-3, 1.0

    dual = _Probed(dit=policy, price=DualPrice(double_rounds=1.0))
    state = dual.initial_state()
    assert state == {
        "price": math.exp(math.log(3e-3)),
        "log_price": math.log(3e-3),
        "drift_ema": None,
        "budget": None,
    }
    state, metrics = asyncio.run(dual.finish([], batch(0, state)))
    assert list(metrics) == [
        "price",
        "probe/drift",
        "probe/calib",
        "probe/drift_ema",
        "probe/budget",
        "probe/drift_over_budget",
        "next_price",
    ]
    assert metrics["probe/drift_over_budget"] == 2.0
    assert math.isclose(metrics["next_price"], 6e-3)
    assert state["price"] == metrics["next_price"] == math.exp(state["log_price"])
    assert (state["drift_ema"], state["budget"]) == (2e-3, 1e-3)

    # Updates of 5 rows do not cut a batch of 24 into equal steps.
    try:
        asyncio.run(dual.update(batch(1, state, size=5)))
    except ValueError as error:
        print(f"uneven updates: {error}")
    else:
        raise AssertionError("a train_batch_size of 5 must not divide 24 rows")
    print("[green]sifr dynamics: the price state advances once per batch[/green]")
