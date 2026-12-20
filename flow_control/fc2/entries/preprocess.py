"""Materialize the training processor's output for reuse."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from pydantic import PositiveInt, field_validator

from flow_control.fc2.data import Source
from flow_control.fc2.data.cache.writer import CacheOutput, payload
from flow_control.fc2.observability.run import Run, observed
from flow_control.fc2.processors import Processor
from flow_control.fc2.runtime import Entry, current, entry_registry, for_each


@entry_registry.register("preprocess")
class Preprocess(Entry):
    type: Literal["preprocess"] = "preprocess"
    data: Source
    processor: Processor
    output: CacheOutput
    concurrency: PositiveInt = 4
    run: Run | None = None

    @field_validator("data")
    @classmethod
    def raw_input(cls, data: Source) -> Source:
        if data.prepared:
            raise ValueError("Preprocess requires raw input rows")
        return data

    @observed
    async def main(self) -> None:
        if current().world.entries.rank:
            # One writer owns the cache. Other ranks continue serving encoders.
            return
        metadata = {
            "transform": self.processor.model_dump(mode="json"),
            "actors": self.processor.preset.encoder_configs(),
        }
        async with self.data.open() as source:
            rows = source.map(self.processor.prepare_training_row)
            loop = asyncio.get_running_loop()
            # All writes and cleanup share one lane. A cancelled to_thread can
            # leave a write running, so cleanup must queue behind those writes.
            with ThreadPoolExecutor(max_workers=1) as pool:
                await loop.run_in_executor(pool, self.output.prepare)
                writer = await loop.run_in_executor(pool, self.output.writer)

                async def process(index: int) -> None:
                    row = await payload(await rows.get(index))
                    await loop.run_in_executor(pool, writer.write, row)

                try:
                    await for_each(process, range(len(rows)), limit=self.concurrency)
                    await loop.run_in_executor(pool, writer.finish, metadata)
                finally:
                    await loop.run_in_executor(pool, writer.close)
