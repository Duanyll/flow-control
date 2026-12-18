"""Generate fixed previews at committed step boundaries."""

import asyncio
import hashlib
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import quote

from pydantic import PositiveInt
from torch import Tensor

from flow_control.fc2.data import Reader, Source
from flow_control.fc2.models import Sampling
from flow_control.fc2.processors import Processor
from flow_control.fc2.runtime import Config, current, for_each, host
from flow_control.utils.tensor import tensor_to_pil


def _save(path: Path, pixels: Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_pil(pixels).save(path)


class Validation(Config):
    every: PositiveInt
    placement: str | None = None
    data: Source
    processor: Processor
    sampling: Sampling
    variants: tuple[str, ...] = ()
    seed: int = 0
    concurrency: PositiveInt = 1
    output: Path

    async def run(self, step: int, shared: Reader | None = None) -> None:
        if step % self.every:
            return
        rt = current()
        programs = [
            self.sampling.model_copy(update={"variant": name}) for name in self.variants
        ] or [self.sampling]
        directory = self.output / f"step_{step:07d}"
        source = nullcontext(shared) if shared is not None else self.data.open()
        async with rt.placement(self.placement), source as rows:
            if not self.data.prepared:
                rows = rows.map(self.processor.prepare_inference_row)

            async def draw(index: int) -> None:
                row = await rows.get(index)
                # Compare variants and training steps at exactly the same initial noise.
                identity = f"{self.seed}:{row['key']}".encode()
                seed = int.from_bytes(hashlib.sha256(identity).digest()[:8], "little")
                request = self.processor.initialize_latents(row, seed)
                for sample in programs:
                    result = await sample(request)
                    pixels = await self.processor.decode_output(result["latents"], row)
                    path = (
                        directory / quote(sample.variant, safe="") / f"{index:06d}.png"
                    )
                    await asyncio.to_thread(_save, path, await host(pixels))

            indices = range(rt.world.rank, len(rows), rt.world.size)
            await for_each(draw, indices, limit=self.concurrency)
