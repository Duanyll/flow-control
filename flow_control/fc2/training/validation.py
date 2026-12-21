"""Generate fixed previews at committed step boundaries and score them."""

import time
from collections.abc import Sequence
from typing import Literal

import torch
from pydantic import PositiveInt

from flow_control.fc2.data import Reader
from flow_control.fc2.inference.batch import BatchGeneration
from flow_control.fc2.observability import events
from flow_control.fc2.rewards import (
    BaseScorer,
    Scorers,
    component_labels,
    component_weights,
)
from flow_control.fc2.runtime import Row, current
from flow_control.utils.logging import get_logger

from .metrics import reward_metrics, timing_metrics

logger = get_logger(__name__)


class Validation(BatchGeneration):
    """Every row of `data` under each variant, into `output/step_XXXXXXX/`."""

    every: PositiveInt
    """Validate after every this many steps of the entry: updates of `steps`,
    prompt batches of a rollout entry."""
    at_start: bool = False
    """Also validate the weights training starts or resumes from."""
    placement: str | None = None
    """Where the actors are while validating. None keeps the entry's.

    Under `lookahead` the batches sampled ahead keep scoring meanwhile, so
    this placement must keep awake, on every rank where the job's `initial`
    placement has them, the scorers, judges and LLM clients the rollout
    program calls and the processor's VAE that decodes for them.
    `LookaheadRollouts` rejects one that does not before its first launch."""
    same_seed: bool = True
    """Draw a key from the same noise at every step. False: from noise that
    moves with the step."""
    reward: Scorers | Literal[False] | None = None
    """Scorers of every preview. None: the scorers the entry trains on, a
    rollout program's, which must then exist, and none under `steps`. False:
    none."""
    log_rewards: bool = True
    """False: score nothing."""
    annotate_output_image: bool = True
    """Preview the processor's annotation of a sample, as `BatchGeneration`
    does when asked to."""

    def scorers(self, default: Sequence[BaseScorer]) -> tuple[BaseScorer, ...]:
        """What scores the previews of an entry that trains on `default`."""
        if not self.log_rewards or self.reward is False:
            return ()
        return tuple(default) if self.reward is None else self.reward

    async def run(
        self,
        step: int,
        shared: Reader | None = None,
        *,
        start: bool = False,
        reward: Sequence[BaseScorer] = (),
        log_step: int | None = None,
    ) -> None:
        """Every entry calls this with `start` before its first update and
        again after each committed step `step`, which names the directory.

        `reward` holds the scorers the entry trains on. Events go to
        `log_step`, by default `step`: a rollout entry passes its count of
        completed optimizer updates.
        """
        if not (self.at_start if start else step % self.every == 0):
            return
        at = step if log_step is None else log_step
        scorers = self.scorers(reward)
        drawing = self
        if not self.same_seed:
            drawing = self.model_copy(update={"seed": self.seed + step})
        logger.info("Validating at step %d", step)
        async with current().placement(self.placement):
            started = time.perf_counter()
            drawn = await drawing.generate(
                self.output.path / f"step_{step:07d}",
                shared,
                scorers=scorers,
                step=at,
            )
            elapsed = time.perf_counter() - started
        timings = timing_metrics(
            "Validating", elapsed, len(drawn), "profile/validation"
        )
        events.metrics(at, timings, local=True)
        if scorers:
            await self.summarize(drawn, scorers, at)

    async def summarize(
        self, drawn: Sequence[Row], scorers: Sequence[BaseScorer], step: int
    ) -> None:
        """Every entry gathers the scores of all previews and reports the
        statistics of each variant at `step`: `val/...` for the first and
        `val/<variant>/...` for the others."""
        entries = current().world.entries
        mine = [(row["variant"], row["reward"], row["reward_raw"]) for row in drawn]
        scores = [
            score for part in await entries.gather("validation", mine) for score in part
        ]
        labels = component_labels(scorers)
        weights = torch.tensor(component_weights(scorers))
        metrics: dict[str, float] = {}
        for position, variant in enumerate(self.variants or (self.sampling.variant,)):
            normalized = [n for v, n, _ in scores if v == variant]
            raw = [r for v, _, r in scores if v == variant]
            if normalized:
                prefix = f"val/{variant}" if position else "val"
                metrics |= reward_metrics(
                    torch.tensor(normalized), torch.tensor(raw), weights, labels, prefix
                )
        events.metrics(step, metrics)
        if entries.rank == 0 and "val/reward_mean" in metrics:
            logger.info(
                "Validation at log step %d: val/reward_mean %.6g",
                step,
                metrics["val/reward_mean"],
            )


if __name__ == "__main__":
    from collections.abc import Mapping
    from pathlib import Path

    from rich import print

    from flow_control.fc2 import register_builtins
    from flow_control.fc2.runtime import Entry, Runtime

    # Run as a script, this file is a second copy of the module the package
    # imports. Take the class from the package path.
    from flow_control.fc2.training import validation as package

    register_builtins()
    asked: list[tuple[str, int, tuple[str, ...], int]] = []
    seen: list[tuple[int, dict[str, float], bool]] = []

    def score(
        index: int, variant: str, count: int
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Normalized and raw values of `count` components."""
        g = torch.Generator().manual_seed(7 * index + len(variant))
        raw = torch.rand(count, generator=g)
        return tuple((raw / 2).tolist()), tuple(raw.tolist())

    class _Canned(package.Validation):
        """Three rows under each variant, without a model."""

        async def generate(
            self,
            directory: Path,
            shared: Reader | None = None,
            *,
            scorers: Sequence[BaseScorer] | None = None,
            step: int = 0,
        ) -> list[Row]:
            labels = component_labels(scorers or ())
            asked.append((directory.name, self.seed, labels, step))
            rows = []
            for index in range(3):
                for variant in self.variants:
                    row = Row(key=f"k{index}", index=index, variant=variant)
                    if scorers:
                        normalized, raw = score(index, variant, len(labels))
                        row = row | {"reward": normalized, "reward_raw": raw}
                    rows.append(row)
            return rows

    class _Seen(events.Sink):
        def metrics(self, step: int, values: Mapping[str, float], local: bool) -> None:
            seen.append((step, dict(values), local))

    def validation(**fields: object) -> package.Validation:
        return _Canned.model_validate(
            {
                "every": 2,
                "data": {"type": "inline", "data": [{"prompt": "p"}]},
                "processor": {"task": "t2i", "preset": "flux1"},
                "sampling": {"dit": "policy"},
                "variants": ["default", "ema"],
                "seed": 3,
                "output": "unused",
                **fields,
            }
        )

    class _Check(Entry):
        type: Literal["validation-check"] = "validation-check"

        async def main(self) -> None:
            from flow_control.fc2.rewards.base import ActorScorer

            trains_on = (ActorScorer.model_validate({"actor": "light"}),)
            async with events.recording(_Seen()):
                plain = validation()
                await plain.run(0, start=True, reward=trains_on)  # at_start off
                await plain.run(1, reward=trains_on)  # not a multiple of 2
                assert not asked and not seen, (asked, seen)
                # A rollout entry: batch 2 after 5 updates, scored by its own.
                await plain.run(2, reward=trains_on, log_step=5)
                assert asked == [("step_0000002", 3, ("light",), 5)], asked
                (at, timings, local), (at_val, metrics, val_local) = seen
                assert at == at_val == 5 and local and not val_local
                assert set(timings) == {
                    "profile/validation/validating_elapsed_s",
                    "profile/validation/validating_items_per_s",
                }, timings
                expected: dict[str, float] = {}
                for variant, prefix in (("default", "val"), ("ema", "val/ema")):
                    table = [score(i, variant, 1) for i in range(3)]
                    normalized, raw = (
                        torch.tensor(c) for c in zip(*table, strict=True)
                    )
                    expected |= reward_metrics(
                        normalized, raw, torch.ones(1), ("light",), prefix
                    )
                assert metrics == expected, (metrics, expected)

                # `steps` trains on nothing; its own scorers, none or no logging.
                asked.clear()
                seen.clear()
                await plain.run(4, start=True)  # unlike FC1, at_start is off
                await plain.run(4)
                pair = validation(reward=["light", "pair"], at_start=True)
                await pair.run(0, start=True, reward=trains_on)
                await validation(reward=False).run(2, reward=trains_on)
                await validation(log_rewards=False, reward="pair").run(2)
                moved = validation(same_seed=False)
                await moved.run(6)
                assert [(seed, labels) for _, seed, labels, _ in asked] == [
                    (3, ()),
                    (3, ("light", "pair")),
                    (3, ()),
                    (3, ()),
                    (9, ()),
                ], asked
                scored = [values for _, values, local in seen if not local]
                assert len(scored) == 1 and "val/ema/raw/pair_mean" in scored[0]

    Runtime(
        device="cpu",
        actors={"light": {"type": "brightness"}, "pair": {"type": "brightness"}},
        entry=_Check(),
    ).run()
    print("[green]validation cadence, log step, scorers, seeds and statistics[/green]")
