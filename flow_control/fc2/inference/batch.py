"""Generate every row of a source with the processor and sampler used for previews."""

import asyncio
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import torch
from pydantic import NonNegativeInt, PositiveInt
from rich.table import Table

from flow_control.fc2.checkpoints.weights import load_snapshot
from flow_control.fc2.data import Reader, Source
from flow_control.fc2.data.plans.auto import AutoPlan
from flow_control.fc2.observability import events
from flow_control.fc2.observability.run import Run, observed
from flow_control.fc2.rewards import BaseScorer, component_labels, component_weights
from flow_control.fc2.runtime import Entry, Row, current, entry_registry, for_each
from flow_control.utils.logging import console

from .generation import Generation
from .report import ReportPath


def reward_fields(sample: Row, scorers: Sequence[BaseScorer]) -> dict[str, Any]:
    """What a report keeps of a scored sample: the weighted `reward` and each
    component's `reward_raw` and `reward_normalized` by label. Nothing for an
    unscored sample."""
    if "reward" not in sample:
        return {}
    labels = component_labels(scorers)
    weights = component_weights(scorers)
    normalized, raw = sample["reward"], sample["reward_raw"]
    return {
        "reward": sum(w * n for w, n in zip(weights, normalized, strict=True)),
        "reward_raw": dict(zip(labels, raw, strict=True)),
        "reward_normalized": dict(zip(labels, normalized, strict=True)),
    }


class BatchGeneration(Generation):
    """A source of requests, the variants to draw and where the samples go."""

    data: Source
    variants: tuple[str, ...] = ()
    """Draw every row under each of these. Empty: the sampling's own variant."""
    concurrency: PositiveInt = 1
    output: ReportPath
    save_extra: bool = False
    """Records hold the whole sample: the source's fields, the conditions and
    what the task decoded. Otherwise `key`, `cost`, `image_size` and the
    decoded fields. Both add the scores."""
    annotate_output_image: bool = False
    """Preview the processor's annotation of a sample, such as the references
    beside an edit or the numbered layers, instead of its `clean_image`.
    Records and scorers always see `clean_image`."""
    log_images: bool | NonNegativeInt = True
    """Report every preview to the sinks of the run, none of them, or only
    this many: the first ones in (variant, index) order."""

    async def prepare(self, raw: Row) -> Row:
        """A raw request as a prepared row: its own fields beside the
        conditions, which win, and the `cost` a cache would record."""
        prepared = raw | await self.processor.prepare_inference_row(raw)
        return prepared | {"cost": self.processor.cost(prepared)}

    async def generate(
        self,
        directory: Path,
        shared: Reader | None = None,
        *,
        scorers: Sequence[BaseScorer] | None = None,
        step: int = 0,
    ) -> list[Row]:
        """Draw this entry rank's share into `directory`.

        Every entry calls it. Rows go in the fixed cost order of
        `AutoPlan(shuffle=False)`, entry rank `r` of `R` taking every `R`-th.
        `step` labels the files it reports. Returns one small row per sample
        of this rank: `key`, `index`, `variant` and, when scored, `reward` and
        `reward_raw`.
        """
        entries = current().world.entries
        variants = self.variants or (self.sampling.variant,)
        scorers = (self.reward or ()) if scorers is None else scorers
        # An entry exchange: before any row is read, so that a rank which
        # draws none joins it too.
        writer = await self.output.open(directory, step)
        drawn: list[Row] = []
        source = nullcontext(shared) if shared is not None else self.data.open()
        async with source as rows:
            order = await asyncio.to_thread(
                AutoPlan(shuffle=False).order, rows, seed=self.seed, epoch=0
            )
            if not self.data.prepared:
                rows = rows.map(self.prepare)

            async def draw(index: int) -> None:
                row = await rows.get(index)
                prompt = row.get("prompt")
                caption = prompt if isinstance(prompt, str) else None
                for variant in variants:
                    sample, decoded = await self.draw(row, variant=variant)
                    sample = await self.score(sample, scorers)
                    scores = reward_fields(sample, scorers)
                    kept = sample.pick("key", "cost", "image_size", *decoded)
                    record = (sample if self.save_extra else kept) | scores
                    preview = None
                    if self.output.previews:
                        preview = (
                            self.processor.annotate_output(sample, row)
                            if self.annotate_output_image
                            else sample["clean_image"]
                        )
                    await writer.write(
                        index, variant, record, preview, scores, caption=caption
                    )
                    summary = {"key": row["key"], "index": index, "variant": variant}
                    drawn.append(sample.pick("reward", "reward_raw") | summary)

            await for_each(
                draw, order[entries.rank :: entries.size], limit=self.concurrency
            )
        await writer.finish(
            {"config": current().model_dump(mode="json")},
            artifacts=None if self.log_images is True else int(self.log_images),
        )
        return drawn


def reward_summary(
    raw: torch.Tensor,
    normalized: torch.Tensor,
    weights: Sequence[float],
    labels: Sequence[str],
    prefix: str,
) -> dict[str, float]:
    """Mean and population std of the weighted reward of `[N, C]` scores and of
    each raw and normalized component."""
    combined = (normalized * torch.tensor(weights, dtype=normalized.dtype)).sum(-1)
    metrics = {
        f"{prefix}/reward_mean": float(combined.mean()),
        f"{prefix}/reward_std": float(combined.std(correction=0)),
    }
    for i, label in enumerate(labels):
        for kind, values in (("raw", raw), ("normalized", normalized)):
            metrics[f"{prefix}/{kind}/{label}_mean"] = float(values[:, i].mean())
            metrics[f"{prefix}/{kind}/{label}_std"] = float(
                values[:, i].std(correction=0)
            )
    return metrics


@entry_registry.register("inference")
class BatchInference(BatchGeneration, Entry):
    type: Literal["inference"] = "inference"
    checkpoint: Path | None = None
    """Sample with the weights of this training snapshot: a `.pt` file, a
    snapshot directory, or a checkpoint root for its newest snapshot."""
    run: Run | None = None

    @observed
    async def main(self) -> None:
        if self.checkpoint is not None:
            await load_snapshot(self.sampling.dit.name, self.checkpoint)
        await events.step(0)
        drawn = await self.generate(self.output.path)
        if self.reward:
            await self.summarize(drawn, self.reward)

    async def summarize(
        self, drawn: Sequence[Row], scorers: Sequence[BaseScorer]
    ) -> None:
        """Every entry gathers the scores of all samples and reports the
        statistics of each variant: `inference/...` for the first and
        `inference/<variant>/...` for the others. The leader prints them."""
        entries = current().world.entries
        mine = [(row["variant"], row["reward_raw"], row["reward"]) for row in drawn]
        scores = [
            score for part in await entries.gather("rewards", mine) for score in part
        ]
        labels = component_labels(scorers)
        if entries.rank == 0 and scores:
            console.rule("[bold green]Reward Summary[/bold green]")
        for position, variant in enumerate(self.variants or (self.sampling.variant,)):
            raw = [raw for v, raw, _ in scores if v == variant]
            if not raw:
                continue
            prefix = f"inference/{variant}" if position else "inference"
            metrics = reward_summary(
                torch.tensor(raw),
                torch.tensor(
                    [normalized for v, _, normalized in scores if v == variant]
                ),
                component_weights(scorers),
                labels,
                prefix,
            )
            events.metrics(0, metrics)
            if entries.rank == 0:
                caption = f"n={len(raw)} samples over {entries.size} rank(s)"
                console.print(
                    _table(metrics, labels, prefix, title=variant, caption=caption)
                )


def _table(
    metrics: dict[str, float],
    labels: Sequence[str],
    prefix: str,
    *,
    title: str,
    caption: str,
) -> Table:
    """FC1's reward summary of the statistics under `prefix`."""
    table = Table(title=title, caption=caption, header_style="bold")
    table.add_column("component")
    for column in ("raw mean", "raw std", "norm mean", "norm std"):
        table.add_column(column, justify="right")
    table.add_row(
        "[bold]weighted[/bold]",
        "—",
        "—",
        f"{metrics[f'{prefix}/reward_mean']:.4f}",
        f"{metrics[f'{prefix}/reward_std']:.4f}",
    )
    for label in labels:
        table.add_row(
            label,
            *(
                f"{metrics[f'{prefix}/{kind}/{label}_{stat}']:.4f}"
                for kind in ("raw", "normalized")
                for stat in ("mean", "std")
            ),
        )
    return table


if __name__ == "__main__":
    from pydantic import TypeAdapter
    from rich import print

    from flow_control.fc2 import register_builtins
    from flow_control.fc2.rewards import RewardModel, Scorers
    from flow_control.fc2.runtime import Runtime, actor_registry

    register_builtins()

    @actor_registry.register("_pair")
    class _Pair(RewardModel):
        type: Literal["_pair"] = "_pair"

        @property
        def labels(self) -> tuple[str, ...]:
            return ("value", "negated")

        @property
        def weights(self) -> tuple[float, ...]:
            return (1.0, 0.0)

        def score_batch(self, rows: list[Row]) -> list[torch.Tensor]:
            raise AssertionError("nothing is scored here")

    class _Check(Entry):
        type: Literal["_check"] = "_check"

        async def main(self) -> None:
            # Labels and weights come from the actors: one component of
            # weight 0.5, then `pair/value` and `pair/negated` of weights 1, 0.
            scorers = TypeAdapter(Scorers).validate_python(
                [{"type": "actor", "actor": "light", "weight": 0.5}, "pair"]
            )
            labels = component_labels(scorers)
            assert labels == ("light", "pair/value", "pair/negated"), labels
            sample = Row(key="k", reward=(0.2, 0.4, -0.4), reward_raw=(2.0, 4.0, -4.0))
            assert reward_fields(sample, scorers) == {
                "reward": 0.5 * 0.2 + 0.4,
                "reward_raw": {"light": 2.0, "pair/value": 4.0, "pair/negated": -4.0},
                "reward_normalized": dict(zip(labels, (0.2, 0.4, -0.4), strict=True)),
            }
            assert reward_fields(Row(key="k"), scorers) == {}

            raw = torch.tensor([[1.0, 2.0, -2.0], [3.0, 6.0, -6.0]])
            weights = component_weights(scorers)
            metrics = reward_summary(raw, raw / 10, weights, labels, "inference")
            # Weighted: 0.25 and 0.75.
            assert abs(metrics["inference/reward_mean"] - 0.5) < 1e-6
            assert abs(metrics["inference/reward_std"] - 0.25) < 1e-6
            assert metrics["inference/raw/pair/value_std"] == 2.0
            assert abs(metrics["inference/normalized/light_mean"] - 0.2) < 1e-6
            assert len(metrics) == 2 + 4 * len(labels)
            table = _table(metrics, labels, "inference", title="default", caption="n=2")
            console.print(table)

    Runtime.model_rebuild(force=True)
    Runtime(
        device="cpu",
        actors={"light": {"type": "brightness"}, "pair": {"type": "_pair"}},
        entry=_Check(),
    ).run()
    print("[green]per-sample reward fields and the reward summary[/green]")
