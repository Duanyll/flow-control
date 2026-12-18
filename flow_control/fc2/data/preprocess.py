"""Materialize the training processor's output for reuse."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from pydantic import PositiveInt, field_validator
from torch import Tensor

from flow_control.fc2.processors import Processor
from flow_control.fc2.runtime import (
    Entry,
    Row,
    current,
    entry_registry,
    for_each,
    host,
)

from .cache import CacheWriter
from .readers import CacheSource, Source


async def _payload(value: Any) -> Any:
    """Save ordinary CPU values, including any nested negative conditions."""
    if isinstance(value, Tensor):
        tensor = await host(value)
        # torch.save serializes the entire storage backing a view. CPU-only
        # actors can return slices of the same microbatch.
        if tensor.untyped_storage().nbytes() > tensor.nbytes:
            return tensor.clone()
        return tensor
    if isinstance(value, Row):
        return {k: await _payload(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple([await _payload(v) for v in value])
    return value


@entry_registry.register("preprocess")
class Preprocess(Entry):
    type: Literal["preprocess"] = "preprocess"
    data: Source
    processor: Processor
    output: CacheSource
    concurrency: PositiveInt = 4

    @field_validator("data")
    @classmethod
    def raw_input(cls, data: Source) -> Source:
        if data.prepared:
            raise ValueError("Preprocess requires raw input rows")
        return data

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
                writer = await loop.run_in_executor(pool, CacheWriter, self.output.path)

                async def process(index: int) -> None:
                    row = await _payload(await rows.get(index))
                    await loop.run_in_executor(pool, writer.write, row)

                try:
                    await for_each(process, range(len(rows)), limit=self.concurrency)
                    await loop.run_in_executor(pool, writer.finish, metadata)
                finally:
                    await loop.run_in_executor(pool, writer.close)
