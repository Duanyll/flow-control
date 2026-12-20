"""Generate every row of a source with the processor and sampler used for previews."""

from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

from pydantic import NonNegativeInt, PositiveInt

from flow_control.fc2.checkpoints.weights import load_snapshot
from flow_control.fc2.data import Reader, Source
from flow_control.fc2.observability import events
from flow_control.fc2.observability.run import Run, observed
from flow_control.fc2.rewards import BaseScorer
from flow_control.fc2.runtime import Entry, Row, current, entry_registry, for_each

from .generation import Generation
from .report import ReportPath


class BatchGeneration(Generation):
    """A source of requests, the variants to draw and where the samples go."""

    data: Source
    variants: tuple[str, ...] = ()
    """Draw every row under each of these. Empty: the sampling's own variant."""
    concurrency: PositiveInt = 1
    output: ReportPath
    log_images: bool | NonNegativeInt = True
    """Report every preview to the sinks of the run, none of them, or only
    this many: the first ones in (variant, index) order."""

    async def generate(
        self,
        directory: Path,
        shared: Reader | None = None,
        *,
        scorers: Sequence[BaseScorer] | None = None,
        step: int = 0,
    ) -> list[Row]:
        """Draw this entry rank's share into `directory`.

        Every entry calls it. `step` labels the files it reports. Returns one
        small row per sample of this rank: `key`, `index`, `variant` and, when
        scored, `reward` and `reward_raw`.
        """
        entries = current().world.entries
        variants = self.variants or (self.sampling.variant,)
        # An entry exchange: before any row is read, so that a rank which
        # draws none joins it too.
        writer = await self.output.open(directory, step)
        drawn: list[Row] = []
        source = nullcontext(shared) if shared is not None else self.data.open()
        async with source as rows:
            if not self.data.prepared:
                rows = rows.map(self.processor.prepare_inference_row)

            async def draw(index: int) -> None:
                row = await rows.get(index)
                prompt = row.get("prompt")
                caption = prompt if isinstance(prompt, str) else None
                for variant in variants:
                    sample = await self.score(await self(row, variant=variant), scorers)
                    scores = sample.pick("reward", "reward_raw")
                    await writer.write(
                        index,
                        variant,
                        sample,
                        sample["clean_image"],
                        scores,
                        caption=caption,
                    )
                    summary = {"key": row["key"], "index": index, "variant": variant}
                    drawn.append(scores | summary)

            indices = range(entries.rank, len(rows), entries.size)
            await for_each(draw, indices, limit=self.concurrency)
        await writer.finish(
            artifacts=None if self.log_images is True else int(self.log_images)
        )
        return drawn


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
        await self.generate(self.output.path)
