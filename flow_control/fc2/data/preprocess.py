"""Materialize the same MapRows program used by online training."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from pydantic import PositiveInt
from torch import Tensor

from flow_control.data.writer import (
    RandomCacheWriter,
    finalize_cache,
    prepare_output_dir,
)
from flow_control.fc2.runtime import Entry, Row, current, entry_registry, for_each, host

from .readers import Cache, MapRows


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
    data: MapRows
    output: Cache
    concurrency: PositiveInt = 4

    async def main(self) -> None:
        if current().world.rank:
            # One writer owns the cache. Other ranks continue serving encoders.
            return
        transform = self.data.transform
        metadata = {
            "backend": "directory",
            "transform": transform.model_dump(mode="json"),
            "actors": transform.preset.encoder_configs(),
        }
        async with self.data.open() as rows:
            path = self.output.path
            await asyncio.to_thread(prepare_output_dir, path, overwrite=False)
            loop = asyncio.get_running_loop()
            # All writes and cleanup share one lane. A cancelled to_thread can
            # leave a write running, so cleanup must queue behind those writes.
            with ThreadPoolExecutor(max_workers=1) as pool:
                writer = await loop.run_in_executor(pool, RandomCacheWriter, 0, path)

                async def process(index: int) -> None:
                    row = await _payload(await rows.get(index))
                    await loop.run_in_executor(pool, writer.write, row)

                try:
                    await for_each(process, range(len(rows)), limit=self.concurrency)
                finally:
                    await loop.run_in_executor(pool, writer.cleanup)
        # Don't publish meta.json if even one row failed.
        await asyncio.to_thread(finalize_cache, path, meta=metadata)
