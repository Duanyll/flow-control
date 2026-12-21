"""Laws for SIFR's price, the multiplier on the drift to the rollout policy.

A law is a pure function of a JSON state. `SifrDynamics` carries the state
between prompt batches and the entry saves it with the committed step.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Annotated, Any, Literal, Self

from pydantic import SerializeAsAny, model_validator

from flow_control.fc2.runtime import Config
from flow_control.utils.registry import Registry, RegistryUnion


class BasePrice(Config, ABC):
    @abstractmethod
    def needs_probe(self) -> bool:
        """Whether `update` is fed the drift and calib probed after each
        prompt batch's last optimizer update."""

    def initial_state(self) -> dict[str, Any]:
        """The state before the first prompt batch, as JSON values."""
        return {}

    @abstractmethod
    def price(self, state: Mapping[str, Any], epoch: int) -> float:
        """The price prompt batch `epoch` (0-based) trains with."""

    def update(
        self, state: Mapping[str, Any], drift: float, calib: float
    ) -> dict[str, Any]:
        """The state after one batch's probe. Called only when `needs_probe`."""
        return dict(state)

    def metrics(self, state: Mapping[str, Any]) -> dict[str, float]:
        """What of the state is worth logging after `update`."""
        return {}


price_registry = Registry("fc2.price", base=BasePrice)
Price = SerializeAsAny[Annotated[BasePrice, RegistryUnion(price_registry, "type")]]


@price_registry.register("schedule")
class ScheduledPrice(BasePrice):
    """Open loop: `min(max, init * 2^(epoch / double_rounds))`, the law `dual`
    follows while the drift stays at least `1 + hmax` times its budget."""

    type: Literal["schedule"] = "schedule"
    init: float = 3e-3
    max: float = 1e-1
    double_rounds: float = 50.0

    def needs_probe(self) -> bool:
        return False

    def price(self, state: Mapping[str, Any], epoch: int) -> float:
        return min(self.max, self.init * 2.0 ** (epoch / self.double_rounds))


def check_init_in_bounds(init: float, bounds: tuple[float, float]) -> None:
    lo, hi = bounds
    if not 0.0 < lo <= init <= hi:
        raise ValueError(f"price init {init} must lie within bounds ({lo}, {hi}).")


def dual_log_step(
    log_price: float,
    ratio: float,
    *,
    hmax: float,
    deadband: float,
    double_rounds: float,
    bounds: tuple[float, float],
) -> tuple[float, float]:
    """One step of the log-space dual law on `ratio = measured / target`:

        h = clip(ratio - 1, -hmax, hmax);  |h| < deadband -> 0
        log price <- clip(log price + (ln 2 / double_rounds) * h, log lo, log hi)

    Returns the new log price and `h`.
    """
    h = max(-hmax, min(hmax, ratio - 1.0))
    if abs(h) < deadband:
        h = 0.0
    lo, hi = bounds
    log_price = max(
        math.log(lo),
        min(math.log(hi), log_price + (math.log(2.0) / double_rounds) * h),
    )
    return log_price, h


@price_registry.register("dual")
class DualPrice(BasePrice):
    """The paper's multiplier update on a relative drift budget.

    `budget = kappa * calib` is frozen at the first probe. Each prompt batch:

        drift_ema <- d * drift_ema + (1 - d) * drift,  d = 2^(-1 / halflife)
        log price <- dual_log_step(log price, drift_ema / budget)

    with the first `drift_ema` the first drift. The new price applies from the
    next batch. The dead band is not in the paper.
    """

    type: Literal["dual"] = "dual"
    init: float = 3e-3
    bounds: tuple[float, float] = (1e-4, 1e-1)
    kappa: float = 1e-3
    """Budget as a fraction of the first batch's `calib`."""
    halflife: float = 10.0
    """Drift EMA half-life in prompt batches."""
    double_rounds: float = 50.0
    """Prompt batches of saturated `h` that double or halve the price."""
    deadband: float = 0.075
    hmax: float = 1.0

    @model_validator(mode="after")
    def check_bounds(self) -> Self:
        check_init_in_bounds(self.init, self.bounds)
        return self

    def needs_probe(self) -> bool:
        return True

    def initial_state(self) -> dict[str, Any]:
        return {"log_price": math.log(self.init), "drift_ema": None, "budget": None}

    def price(self, state: Mapping[str, Any], epoch: int) -> float:
        return math.exp(state["log_price"])

    def update(
        self, state: Mapping[str, Any], drift: float, calib: float
    ) -> dict[str, Any]:
        budget, previous = state["budget"], state["drift_ema"]
        if budget is None:
            budget = self.kappa * calib
        decay = 2.0 ** (-1.0 / self.halflife)
        drift_ema = (
            drift if previous is None else decay * previous + (1.0 - decay) * drift
        )
        log_price, _ = dual_log_step(
            state["log_price"],
            drift_ema / budget,
            hmax=self.hmax,
            deadband=self.deadband,
            double_rounds=self.double_rounds,
            bounds=self.bounds,
        )
        return {"log_price": log_price, "drift_ema": drift_ema, "budget": budget}

    def metrics(self, state: Mapping[str, Any]) -> dict[str, float]:
        drift_ema, budget = state["drift_ema"], state["budget"]
        if drift_ema is None or budget is None:
            return {}
        return {
            "drift_ema": drift_ema,
            "budget": budget,
            "drift_over_budget": drift_ema / budget,
        }


if __name__ == "__main__":
    import json

    from pydantic import TypeAdapter, ValidationError
    from rich import print

    # Open loop: an init of 3e-3 or 1e-2 reaches the 0.1 cap at the real-valued
    # batches 50 * log2(0.1 / init) = 253.0 or 166.1, so the first whole batch
    # at the cap is 253 or 167.
    slow, fast = ScheduledPrice(init=3e-3), ScheduledPrice(init=1e-2)
    assert not slow.needs_probe() and slow.initial_state() == {}
    assert slow.price({}, 0) == 3e-3 and abs(slow.price({}, 50) - 6e-3) < 1e-12
    assert next(e for e in range(1000) if slow.price({}, e) >= 0.1) == 253
    assert next(e for e in range(1000) if fast.price({}, e) >= 0.1) == 167

    def run(
        law: DualPrice, state: Mapping[str, Any], drift: float, calib: float, n: int
    ) -> dict[str, Any]:
        for _ in range(n):
            # The state is JSON: it survives the checkpoint header unchanged.
            state = json.loads(json.dumps(law.update(state, drift, calib)))
        return dict(state)

    # Saturated drift doubles the price every 50 batches, the dead band freezes
    # it, and the bounds clamp it.
    dual = DualPrice(init=3e-3)
    state = dual.initial_state()
    assert dual.needs_probe() and dual.metrics(state) == {}
    assert math.isclose(dual.price(state, 0), 3e-3)
    state = run(dual, state, 1.0, 1.0, 1)  # budget 1e-3, drift over budget 1000
    assert dual.metrics(state) == {
        "drift_ema": 1.0,
        "budget": 1e-3,
        "drift_over_budget": 1000.0,
    }
    state = run(dual, state, 1.0, 123.0, 49)  # calib counts at the first probe only
    assert state["budget"] == 1e-3 and math.isclose(dual.price(state, 50), 6e-3)
    assert math.isclose(dual.price(run(dual, state, 1.0, 1.0, 1000), 0), 0.1)
    assert math.isclose(dual.price(state, 0), 6e-3)  # a law never writes its input
    inside = run(dual, dual.initial_state(), 1.05e-3, 1.0, 200)
    assert math.isclose(dual.price(inside, 0), 3e-3)
    below = run(dual, run(dual, dual.initial_state(), 1.0, 1.0, 1), 0.0, 1.0, 1000)
    assert math.isclose(dual.price(below, 0), 1e-4)  # h = -1 halves to the floor
    assert dual_log_step(
        0.0, 1.5, hmax=1.0, deadband=0.075, double_rounds=1.0, bounds=(0.5, 4.0)
    ) == (0.5 * math.log(2.0), 0.5)

    adapter = TypeAdapter(Price)
    assert adapter.validate_python({"type": "dual", "kappa": 0.01}) == DualPrice(
        kappa=0.01
    )
    try:
        adapter.validate_python({"type": "dual", "init": 1.0})
    except ValidationError as error:
        print(f"init outside the bounds: {error.errors()[0]['msg']}")
    else:
        raise AssertionError("an init outside the bounds must be rejected")
    print("[green]price laws: schedule cap, dual doubling, dead band, bounds[/green]")
