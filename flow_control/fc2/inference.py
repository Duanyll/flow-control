"""Generate images with the same processor and sampler used for previews."""

import asyncio
import hashlib
from contextlib import nullcontext
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from pydantic import PositiveInt
from torch import Tensor

from flow_control.fc2.data import Reader, Source
from flow_control.fc2.models import Sampling
from flow_control.fc2.processors import Processor
from flow_control.fc2.runtime import (
    Config,
    Entry,
    current,
    entry_registry,
    for_each,
    host,
)
from flow_control.utils.tensor import tensor_to_pil


def _save(path: Path, pixels: Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_pil(pixels).save(path)


class ImageGeneration(Config):
    data: Source
    processor: Processor
    sampling: Sampling
    variants: tuple[str, ...] = ()
    seed: int = 0
    concurrency: PositiveInt = 1
    output: Path

    async def generate(self, directory: Path, shared: Reader | None = None) -> None:
        rt = current()
        programs = [
            self.sampling.model_copy(update={"variant": name}) for name in self.variants
        ] or [self.sampling]
        source = nullcontext(shared) if shared is not None else self.data.open()
        async with source as rows:
            if not self.data.prepared:
                rows = rows.map(self.processor.prepare_inference_row)

            async def draw(index: int) -> None:
                row = await rows.get(index)
                # Compare variants and training steps at exactly the same initial noise.
                identity = f"{self.seed}:{row['key']}".encode()
                digest = hashlib.sha256(identity).digest()
                seed = int.from_bytes(digest[:8], "little")
                request = self.processor.initialize_latents(row, seed) | {
                    "sampling_seed": int.from_bytes(digest[8:16], "little")
                }
                for sample in programs:
                    result = await sample(request)
                    decoded = await self.processor.decode_output(result["latents"], row)
                    path = (
                        directory / quote(sample.variant, safe="") / f"{index:06d}.png"
                    )
                    pixels = await host(decoded["clean_image"])
                    await asyncio.to_thread(_save, path, pixels)

            indices = range(rt.world.entries.rank, len(rows), rt.world.entries.size)
            await for_each(draw, indices, limit=self.concurrency)


@entry_registry.register("inference")
class BatchInference(ImageGeneration, Entry):
    type: Literal["inference"] = "inference"

    async def main(self) -> None:
        await self.generate(self.output)
