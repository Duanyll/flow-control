"""SIFR (Stable Signed Flow Reinforcement), arXiv:2611.09175.

:class:`SifrObjective` is the loss, :class:`SifrTrainer` the
:class:`~flow_control.training.endpoint.EndpointTrainer` preset with the
per-epoch price controller and its probe::

    "launch": {"type": "sifr", ...},
    "model": {..., "variants": {
        "default": {"type": "lora", ...},
        "old": {"type": "ema", "of": "default", "decay": 0.5, "every": "epoch"}}},
    "objective": {"type": "sifr"},
    "price": {"type": "dual", "init": 3e-3},

Signed advantages reinforce high-reward samples and unfit low-reward ones; a
drift penalty to the rollout policy, priced by a Lagrange multiplier, keeps the
updates stable. In flow_control's convention (``t = 1`` is noise,
flow-matching target ``eps - x0``) the per-row loss is::

    L_row = A · ||v_θ − (eps − x0)||²  +  λ · ||v_θ − v_old||²  +  λ_base · ||v_θ − v_base||²

with ``A`` the group-normalised advantage (detached), ``v_old`` the round-start
EMA policy (the ``old`` model variant, detached, also the rollout policy) and
``λ`` the *price*, a scalar set once per epoch by a :class:`BasePrice`
controller. Every squared norm is a mean over latent elements, so the sign
flip relative to the paper's convention (``v_rf = −v_flow``) cancels and no
coefficient needs re-deriving.

The last term is the paper's optional second constraint, to a frozen
reference, at a fixed coefficient ``λ_base`` = ``objective.base_price`` instead
of a multiplier of its own: a trust region to the frozen base model
(``v_base``, the built-in ``base`` variant = the loaded weights, detached),
Flow-GRPO's KL-to-reference in velocity space. ``v_old`` follows the policy
round by round, so it cannot pull back a policy whose whole group has slid to
one output (identical members get zero advantage); ``v_base`` does not move.
``base_price`` 0 (the default) drops the term and its extra forward.

Price controllers:

* ``dual`` — the paper's multiplier update: after each epoch's optimizer
  steps, a no-grad *probe* re-draws ``(t, eps)`` for the rollouts, measures
  ``drift = mean ||v_θ − v_old||²`` and (first epoch only) ``calib = mean
  ||(eps − x0) − v_old||²``, and moves ``log λ`` by ``ln2/double_rounds`` (the
  paper's ``τ``) times ``clip(drift_ema / (κ·calib) − 1, ±hmax)``. The dead
  band is not in the paper.
* ``schedule`` — not in the paper: the open-loop law ``dual`` follows while
  ``drift_ema`` stays at least ``(1 + hmax)`` times the budget,
  ``λ_e = min(λ_max, λ_0 · 2^(e / double_rounds))``, without the probe.
"""

import math
from abc import ABC, abstractmethod
from typing import Annotated, Any, Literal

import torch
import torch.distributed as dist
from pydantic import (
    BaseModel,
    ConfigDict,
    NonNegativeFloat,
    PrivateAttr,
    model_validator,
)

from flow_control.adapters.variants import EmaVariant
from flow_control.samplers import Row
from flow_control.utils.logging import get_logger
from flow_control.utils.registry import Registry, RegistryUnion
from flow_control.utils.tensor import deep_move_to_device

from .endpoint import (
    BaseObjective,
    EndpointTrainer,
    EndpointTrainItem,
    LossOutput,
    Objective,
    objective_registry,
)
from .mixins import trainer_registry
from .train_timesteps import ContinuousTimesteps, TrainTimesteps
from .weighting import PowerLawTimestepWeighting

logger = get_logger(__name__)


# --------------------------------- Objective -------------------------------- #


@objective_registry.register("sifr")
class SifrObjective(BaseObjective):
    """``A·||v − target||² + λ·||v − v_old||² [+ λ_base·||v − v_base||²]`` per
    row (see the module doc).

    ``λ`` is not a config field: :class:`SifrTrainer` sets it from its
    price controller before every epoch through :meth:`set_price`.
    """

    type: Literal["sifr"] = "sifr"
    base_price: NonNegativeFloat = 0.0
    """``λ_base``: fixed coefficient of the trust region to the frozen base
    model, one more no-grad forward (the ``base`` variant) per micro-batch.
    ``0`` drops the term and the forward."""

    _price: float | None = PrivateAttr(default=None)

    def set_price(self, price: float) -> None:
        self._price = price

    def rollout_variant(self) -> str:
        return "old"

    def required_variants(self) -> frozenset[str]:
        return frozenset({"old", "base"} if self.base_price > 0 else {"old"})

    def compute(
        self, point: Row, current: torch.Tensor, aux: dict[str, torch.Tensor]
    ) -> LossOutput:
        if self._price is None:
            raise RuntimeError(
                "SifrObjective has no price; the trainer must call "
                "set_price() before the epoch's loss evaluations."
            )
        old = aux["old"].detach()
        target = point["noise"] - point["clean_latents"]

        reward_term = ((current - target) ** 2).mean()
        drift_term = ((current - old) ** 2).mean()
        advantage = point["advantage"].reshape(())
        loss = advantage * reward_term + self._price * drift_term

        metrics: dict[str, torch.Tensor] = {
            "reward_term": reward_term.detach(),
            "drift": drift_term.detach(),
            "calib": ((target - old) ** 2).mean().detach(),
        }
        if self.base_price > 0:
            base = aux["base"].detach()
            drift_base = ((current - base) ** 2).mean()
            loss = loss + self.base_price * drift_base
            metrics["drift_base"] = drift_base.detach()
            metrics["calib_base"] = ((target - base) ** 2).mean().detach()
        metrics["loss"] = loss.detach()
        return LossOutput(loss=loss, metrics=metrics)


# ----------------------------- Price controllers ---------------------------- #


class BasePrice(BaseModel, ABC):
    """Per-epoch law for the price ``λ``; state (if any) rides the checkpoint."""

    type: str
    model_config = ConfigDict(extra="forbid")

    @abstractmethod
    def needs_probe(self) -> bool:
        """Whether :meth:`update` must be fed a post-step drift/calib probe."""
        ...

    @abstractmethod
    def price(self, epoch: int) -> float:
        """``λ`` for epoch ``epoch`` (0-based)."""
        ...

    def update(self, drift: float, calib: float) -> None:
        """Consume the epoch-end probe (only called when :meth:`needs_probe`)."""

    def metrics(self) -> dict[str, float]:
        """Controller state worth logging after :meth:`update`; ``{}`` if none."""
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        pass


price_registry: Registry[BasePrice] = Registry("price", base=BasePrice)


@price_registry.register("schedule")
class ScheduledPrice(BasePrice):
    """Open-loop ``λ_e = min(max, init · 2^(e / double_rounds))``."""

    type: Literal["schedule"] = "schedule"
    init: float = 3e-3
    max: float = 1e-1
    double_rounds: float = 50.0

    def needs_probe(self) -> bool:
        return False

    def price(self, epoch: int) -> float:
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
    """One step of the log-space dual law on ``ratio = measured / target``::

        h = clip(ratio − 1, −hmax, hmax);  |h| < deadband → 0
        log λ ← clip(log λ + (ln 2 / double_rounds)·h, log lo, log hi)

    Returns the new ``log λ`` and ``h``.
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
    """Dual controller on a relative drift budget.

    ``budget = kappa · calib`` is frozen at the first probe. Each epoch::

        drift_ema ← d·drift_ema + (1−d)·drift,  d = 2^(−1/halflife)   (first: drift)
        h = clip(drift_ema / budget − 1, −hmax, hmax);  |h| < deadband → 0
        log λ ← clip(log λ + (ln 2 / double_rounds)·h, log lo, log hi)

    The new ``λ`` applies from the next epoch.
    """

    type: Literal["dual"] = "dual"
    init: float = 3e-3
    bounds: tuple[float, float] = (1e-4, 1e-1)
    kappa: float = 1e-3
    """Budget as a fraction of the first-epoch ``calib``."""
    halflife: float = 10.0
    """Drift EMA half-life in epochs."""
    double_rounds: float = 50.0
    """Epochs of saturated ``h`` needed to double (or halve) ``λ``."""
    deadband: float = 0.075
    hmax: float = 1.0

    _log_price: float = PrivateAttr(default=0.0)
    _drift_ema: float | None = PrivateAttr(default=None)
    _budget: float | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def check_bounds(self):
        check_init_in_bounds(self.init, self.bounds)
        return self

    def model_post_init(self, context: Any) -> None:
        self._log_price = math.log(self.init)

    def needs_probe(self) -> bool:
        return True

    def price(self, epoch: int) -> float:
        return math.exp(self._log_price)

    def update(self, drift: float, calib: float) -> None:
        if self._budget is None:
            self._budget = self.kappa * calib
        decay = 2.0 ** (-1.0 / self.halflife)
        self._drift_ema = (
            drift
            if self._drift_ema is None
            else decay * self._drift_ema + (1.0 - decay) * drift
        )
        self._log_price, _ = dual_log_step(
            self._log_price,
            self._drift_ema / self._budget,
            hmax=self.hmax,
            deadband=self.deadband,
            double_rounds=self.double_rounds,
            bounds=self.bounds,
        )

    def metrics(self) -> dict[str, float]:
        if self._drift_ema is None or self._budget is None:
            return {}
        return {
            "drift_ema": self._drift_ema,
            "budget": self._budget,
            "drift_over_budget": self._drift_ema / self._budget,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "log_price": self._log_price,
            "drift_ema": self._drift_ema,
            "budget": self._budget,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._log_price = state["log_price"]
        self._drift_ema = state["drift_ema"]
        self._budget = state["budget"]


Price = Annotated[BasePrice, RegistryUnion(price_registry, "type")]


# ---------------------------------- Trainer --------------------------------- #


@trainer_registry.register("sifr")
class SifrTrainer(EndpointTrainer):
    """:class:`EndpointTrainer` preset for the SIFR objective plus the
    per-epoch price controller and its probe.

    Defaults: ``k = 24`` continuous power-law timesteps on the shift-3 grid, no
    gradient clipping. The ``old`` policy is a model variant the config
    declares, the paper's constant EMA(0.5) stepped once per epoch::

        "old": {"type": "ema", "of": "default", "decay": 0.5, "every": "epoch"}

    ``S`` optimizer steps per epoch come from ``train_batch_size``
    (``= prompts · rollouts · k / S``); an EMA among ``validation_variants``
    also moves once per epoch (``every: "epoch"``), not every optimizer step.
    """

    training_type: str = "sifr"
    objective: Objective = SifrObjective()
    train_timesteps: TrainTimesteps = ContinuousTimesteps(
        count=24, weighting=PowerLawTimestepWeighting(alpha=1.0, shift=3.0)
    )
    clip_grad_norm: float = 0.0

    price: Price = DualPrice()
    probe_fraction: float = 1.0
    """Fraction of the epoch's rollouts the ``dual`` probe evaluates (a random
    subset, all ``k`` fresh draws each). Smaller values only cheapen the
    drift/calib estimates."""

    @model_validator(mode="after")
    def check_recipe(self):
        if not isinstance(self.objective, SifrObjective):
            raise ValueError(
                f"launch.type 'sifr' requires objective.type 'sifr', "
                f"got {self.objective.type!r}."
            )
        if not 0.0 < self.probe_fraction <= 1.0:
            raise ValueError(
                f"probe_fraction must be in (0, 1], got {self.probe_fraction}."
            )
        if isinstance(self.train_timesteps, ContinuousTimesteps):
            prompts = self.num_prompts_per_epoch
            members = self.rollout.members_per_prompt(self.num_rollouts_per_prompt)
            count = self.train_timesteps.count
            rows = prompts * members * count
            if rows % self.train_batch_size:
                raise ValueError(
                    f"train_batch_size ({self.train_batch_size}) must divide the "
                    f"{rows} train rows per epoch ({prompts} prompts x {members} "
                    f"members x k={count}), so that each of an epoch's S optimizer "
                    "steps trains on train_batch_size rows."
                )
        return self

    @model_validator(mode="after")
    def check_variants(self):
        """The protocol moves both EMAs once per epoch, after the epoch's ``S``
        optimizer steps (and the probe)."""
        variants = self.model.variants
        old = variants.get("old")
        if not (isinstance(old, EmaVariant) and old.every == "epoch"):
            raise ValueError(
                "SIFR samples with and prices the drift to model.variants.old, the "
                "round-start policy: declare it as an EMA stepped once per epoch, "
                '{"type": "ema", "of": "default", "decay": 0.5, "every": "epoch"}; '
                f"got {old!r}."
            )
        for name in self.validation_variants:
            variant = variants.get(self.model.resolve(name))
            if isinstance(variant, EmaVariant) and variant.every != "epoch":
                raise ValueError(
                    f"validation variant {name!r} is an EMA stepped every "
                    f"{variant.every!r}; the SIFR protocol moves the evaluation EMA "
                    'once per epoch like the old one: set "every": "epoch".'
                )
        return self

    @property
    def _sifr_objective(self) -> SifrObjective:
        assert isinstance(self.objective, SifrObjective)
        return self.objective

    # ------------------------------ Checkpointing ------------------------------- #

    def state_dict(self):
        state = super().state_dict()
        state["price"] = self.price.state_dict()
        return state

    def load_state_dict(self, state_dict: dict[str, Any]):
        super().load_state_dict(state_dict)
        self.price.load_state_dict(state_dict["price"])
        if self.price.needs_probe() and not self.price.metrics():
            # DCP loads partially: a checkpoint written under another price
            # type leaves the template untouched, so the controller would
            # silently restart at ``init`` mid-run.
            logger.warning(
                "Resumed checkpoint carries no %r price-controller state; the "
                "controller starts from init=%.3g at epoch %d.",
                self.price.type,
                self.price.price(0),
                state_dict.get("current_epoch", 0),
            )

    # --------------------------------- Epoch ----------------------------------- #

    def _train_on_rollouts(self, rows: list[Row], advantages: torch.Tensor) -> None:
        price = self.price.price(self._current_epoch)
        self._sifr_objective.set_price(price)
        super()._train_on_rollouts(rows, advantages)

        metrics: dict[str, float] = {"train/price": price}
        if self.price.needs_probe():
            drift, calib = self._probe(rows)
            self.price.update(drift, calib)
            metrics["probe/drift"] = drift
            metrics["probe/calib"] = calib
            metrics.update(
                {f"probe/{key}": value for key, value in self.price.metrics().items()}
            )
        metrics["train/next_price"] = self.price.price(self._current_epoch + 1)
        self.log_metrics(metrics, self._current_step)

    @torch.no_grad()
    def _probe(self, rows: list[Row]) -> tuple[float, float]:
        """Post-step drift / calib over a fresh ``(t, eps)`` draw per rollout.

        Same distribution as the train plan but an independent draw, before the
        epoch-end EMA step moves ``old``. Every rank probes the same number of
        whole rollouts, and the rank sums are all-reduced so every rank feeds
        the controller the same numbers.
        """
        num_rollouts = max(1, int(len(rows) * self.probe_fraction))
        items = [
            EndpointTrainItem(index, sigma)
            for index in torch.randperm(len(rows)).tolist()[:num_rollouts]
            for sigma in self.train_timesteps.draw(rows[index]["sigmas"])
        ]

        was_training = self.transformer.training
        self.transformer.eval()
        sums = torch.zeros(3, device=self.device, dtype=torch.float64)
        for micro_items in self.iter_train_micro_batches(items):
            points: list[Row] = []
            for item in micro_items:
                row = deep_move_to_device(rows[item.rollout_idx], self.device)
                points.append(
                    self.noised_point(
                        row, item.sigma, torch.randn_like(row["clean_latents"].float())
                    )
                )
            current = self.predict_training(points)
            with self.model.use_variant("old"):
                old = self.predict_training(points)
            for point, v_current, v_old in zip(points, current, old, strict=True):
                target = point["noise"] - point["clean_latents"]
                sums[0] += ((v_current - v_old) ** 2).mean()
                sums[1] += ((target - v_old) ** 2).mean()
                sums[2] += 1.0
        if was_training:
            self.transformer.train()

        if dist.is_initialized():
            dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        drift_sum, calib_sum, count = sums.tolist()
        return drift_sum / count, calib_sum / count


if __name__ == "__main__":
    from rich import print

    torch.manual_seed(0)
    shape = (1, 4, 6, 6)

    def train_point(x0: torch.Tensor, noise: torch.Tensor, advantage: float) -> Row:
        """What ``EndpointTrainer._loss_batched`` hands the objective."""
        return {
            "clean_latents": x0,
            "noise": noise,
            "sigma": 0.7,
            "noisy_latents": 0.3 * x0 + 0.7 * noise,
            "advantage": torch.tensor([advantage]),
        }

    point = train_point(torch.randn(shape), torch.randn(shape), -1.5)
    target = point["noise"] - point["clean_latents"]
    current = torch.randn(shape, requires_grad=True)
    old = torch.randn(shape)
    objective = SifrObjective()
    assert objective.rollout_variant() == "old"
    assert objective.required_variants() == {"old"}
    price = 3e-3
    objective.set_price(price)

    # Signed form vs its gradient-equivalent detached form
    #   λ · || v − sg[ v_old + (A/λ) · (target − v) ] ||²
    out = objective.compute(point, current, {"old": old})
    (grad_signed,) = torch.autograd.grad(out.loss, current)
    adv = point["advantage"].reshape(())
    detached_target = (old + (adv / price) * (target - current)).detach()
    loss_detached = price * ((current - detached_target) ** 2).mean()
    (grad_detached,) = torch.autograd.grad(loss_detached, current)
    assert torch.allclose(grad_signed, grad_detached, atol=1e-6), (
        grad_signed.norm(),
        grad_detached.norm(),
    )
    assert out.loss.ndim == 0 and out.loss.requires_grad
    assert all(m.ndim == 0 and not m.requires_grad for m in out.metrics.values())

    # Base trust region: the gradient is the sum of the three terms' closed-form
    # gradients 2/N·(A·(v − target) + λ·(v − v_old) + λ_base·(v − v_base)), and the
    # logged drift_base is the priced term. (λ_base 0, the default above, reads
    # only "old".)
    base_price = 0.5
    with_base = SifrObjective(base_price=base_price)
    assert with_base.required_variants() == {"old", "base"}
    with_base.set_price(price)
    v_base = torch.randn(shape)
    out_base = with_base.compute(point, current, {"old": old, "base": v_base})
    (grad_base,) = torch.autograd.grad(out_base.loss, current)
    closed_form = (2 / current.numel()) * (
        adv * (current - target)
        + price * (current - old)
        + base_price * (current - v_base)
    )
    assert torch.allclose(grad_base, closed_form.detach(), atol=1e-6)
    assert torch.allclose(
        out_base.loss, out.loss + base_price * out_base.metrics["drift_base"]
    )

    # A missing price is a programming error, not a silent λ = 0.
    try:
        SifrObjective().compute(point, current, {"old": old})
    except RuntimeError as exc:
        print(f"[green]unset price raises:[/] {exc}")
    else:
        raise AssertionError("compute() without set_price() must raise")

    # Open-loop schedule: λ_0 3e-3 / 1e-2 reach the 0.1 cap at the real-valued
    # epochs 50*log2(0.1/λ_0) = 253.0 / 166.1, so the first integer epoch at the
    # cap is 253 / 167.
    sd3 = ScheduledPrice(init=3e-3)
    flux = ScheduledPrice(init=1e-2)
    assert sd3.price(0) == 3e-3 and abs(sd3.price(50) - 6e-3) < 1e-12
    first_cap = next(e for e in range(1000) if sd3.price(e) >= 0.1)
    assert first_cap == 253, first_cap
    first_cap = next(e for e in range(1000) if flux.price(e) >= 0.1)
    assert first_cap == 167, first_cap

    # Dual controller: saturated drift doubles λ every 50 epochs, the dead band
    # freezes it, and the bounds clamp it.
    dual = DualPrice(init=3e-3)
    assert math.isclose(dual.price(0), 3e-3) and dual.metrics() == {}
    dual.update(drift=1.0, calib=1.0)  # budget = 1e-3, drift/budget = 1000
    assert dual.metrics()["budget"] == 1e-3
    for _ in range(49):
        dual.update(drift=1.0, calib=123.0)  # calib is frozen after the first probe
    assert math.isclose(dual.price(50), 6e-3), dual.price(50)
    state = dual.state_dict()
    for _ in range(1000):
        dual.update(drift=1.0, calib=1.0)
    assert math.isclose(dual.price(0), 0.1)
    dual.load_state_dict(state)
    assert math.isclose(dual.price(0), 6e-3)
    in_band = DualPrice(init=3e-3)
    for _ in range(200):
        in_band.update(drift=1.05e-3, calib=1.0)
    assert math.isclose(in_band.price(0), 3e-3), in_band.price(0)
    below = DualPrice(init=3e-3)
    below.update(drift=1.0, calib=1.0)
    for _ in range(1000):
        below.update(
            drift=0.0, calib=1.0
        )  # h = -1: halves every 50 epochs to the floor
    assert math.isclose(below.price(0), 1e-4)
    try:
        DualPrice(init=1.0)
    except ValueError as exc:
        print(f"[green]init outside bounds rejected:[/] {exc}")
    else:
        raise AssertionError("init outside bounds must be rejected")

    print(
        {k: round(v.item(), 4) for k, v in out.metrics.items()},
        f"|grad|={grad_signed.norm().item():.4f}",
    )
    print("[green]sifr checks passed[/green]")
