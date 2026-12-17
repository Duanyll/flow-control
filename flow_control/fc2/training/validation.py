"""Generate fixed previews at committed step boundaries."""

import asyncio
import hashlib
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote

from pydantic import Field, PositiveInt
from torch import Tensor

from flow_control.fc2.data import Cache, Reader
from flow_control.fc2.models import Sampling
from flow_control.fc2.processors import Flux1Decode, Flux1Text
from flow_control.fc2.runtime import Config, Row, current, for_each, host
from flow_control.utils.tensor import tensor_to_pil

type Side = Annotated[PositiveInt, Field(multiple_of=16)]


class Prompts(Flux1Text):
    """Online text-to-image inputs have no training image to encode."""

    type: Literal["prompts"] = "prompts"
    prompts: tuple[str, ...] = Field(min_length=1)
    resolution: tuple[Side, Side]
    negative_prompt: str | None = None

    @asynccontextmanager
    async def open(self) -> AsyncGenerator[Reader]:
        async def get(index: int) -> Row:
            prompt = self.prompts[index]
            row = await self.encode_prompt(prompt)
            if self.negative_prompt is not None:
                row = row | {"negative": await self.encode_prompt(self.negative_prompt)}
            return row | {"key": str(index), "image_size": self.resolution}

        yield Reader(len(self.prompts), get)


def _save(path: Path, pixels: Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_pil(pixels).save(path)


class Validation(Config):
    every: PositiveInt
    placement: str | None = None
    data: Cache | Prompts = Field(discriminator="type")
    sampling: Sampling
    variants: tuple[str, ...] = ()
    decode: Flux1Decode = Flux1Decode()
    seed: int = 0
    concurrency: PositiveInt = 1
    output: Path

    async def run(self, step: int) -> None:
        if step % self.every:
            return
        rt = current()
        programs = [
            self.sampling.model_copy(update={"variant": name}) for name in self.variants
        ] or [self.sampling]
        directory = self.output / f"step_{step:07d}"
        async with rt.placement(self.placement), self.data.open() as rows:

            async def draw(index: int) -> None:
                row = await rows.get(index)
                # Compare variants and training steps at exactly the same initial noise.
                identity = f"{self.seed}:{row['key']}".encode()
                seed = int.from_bytes(hashlib.sha256(identity).digest()[:8], "little")
                size = row["image_size"]
                request = row | {"noisy_latents": self.decode.noise(size, seed)}
                for sample in programs:
                    result = await sample(request)
                    pixels = await self.decode(result["latents"], size)
                    path = (
                        directory / quote(sample.variant, safe="") / f"{index:06d}.png"
                    )
                    await asyncio.to_thread(_save, path, await host(pixels))

            indices = range(rt.world.rank, len(rows), rt.world.size)
            await for_each(draw, indices, limit=self.concurrency)
