"""Materialize a processor's output for reuse."""

import asyncio
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, Literal

from pydantic import PositiveInt, field_validator
from rich.progress import Progress

from flow_control.fc2.data import Source
from flow_control.fc2.data.cache.writer import CacheOutput, payload
from flow_control.fc2.observability.run import Run, observed
from flow_control.fc2.processors import Processor
from flow_control.fc2.runtime import Entry, Row, current, entry_registry, for_each
from flow_control.utils.logging import console, dump_if_failed, get_logger

logger = get_logger(__name__)

INFERENCE_KEPT = ("key", "cost", "image_size", "num_layers", "guidance")
"""Fields an inference row stores even when a task passes the source row's value
through: the cache index reads key, cost and image_size, and sampling reads
image_size, guidance and qwen_layered's num_layers."""


@contextmanager
def _key_hint() -> Generator[None]:
    """A cache refuses keys that repeat or cannot name a file. Point at the fix."""
    try:
        yield
    except ValueError as error:
        error.add_note("Set reassign_keys to key the rows by their source position.")
        raise


@entry_registry.register("preprocess")
class Preprocess(Entry):
    """Every entry rank prepares every n-th row from its own rank on and writes
    its own part of `output`. The leader publishes the parts as one cache. Any
    row that fails ends the job, and nothing is published."""

    type: Literal["preprocess"] = "preprocess"
    data: Source
    processor: Processor
    output: CacheOutput
    processing_mode: Literal["training", "inference"] = "training"
    """`training` stores what `prepare_training_row` returns. `inference`
    stores the conditions of `prepare_inference_row` and their `cost`."""
    save_extra: bool = False
    """Also store the source fields. Prepared fields win, so `prompt` is the
    effective one. Reward models of RL jobs read the source fields."""
    reassign_keys: bool = False
    """Key every row by its position in the source, for keys that repeat or
    cannot name a cache file."""
    concurrency: PositiveInt = 4
    """Rows each entry rank prepares at the same time."""
    run: Run | None = None

    @field_validator("data")
    @classmethod
    def raw_input(cls, data: Source) -> Source:
        if data.prepared:
            raise ValueError("Preprocess requires raw input rows")
        return data

    async def process(self, raw: Row) -> Row:
        """What the cache stores of a decoded source row."""
        training = self.processing_mode == "training"
        prepared = await self.processor.prepare_row(raw, training=training)
        if not training:
            prepared = prepared | {"cost": self.processor.cost(prepared)}
        if self.save_extra:
            return raw | prepared
        if training:
            return prepared
        # An inference row carries the request's own fields along. Keep what
        # the processor added or replaced.
        return Row(
            {
                name: value
                for name, value in prepared.items()
                if name in INFERENCE_KEPT or name not in raw or raw[name] is not value
            }
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "mode": self.processing_mode,
            "processor": self.processor.model_dump(mode="json"),
            "actors": self.processor.preset.encoder_configs(),
        }

    @observed
    async def main(self) -> None:
        entries = current().world.entries
        loop = asyncio.get_running_loop()
        async with self.data.open() as source:
            if not len(source):
                raise ValueError("The source has no rows to preprocess")
            mine = range(entries.rank, len(source), entries.size)
            # All writes and cleanup share one lane. A cancelled to_thread can
            # leave a write running, so cleanup must queue behind those writes.
            with (
                ThreadPoolExecutor(max_workers=1) as pool,
                Progress(console=console, transient=True) as progress,
            ):

                async def run[T](work: Callable[..., T], *args: Any) -> T:
                    return await loop.run_in_executor(pool, work, *args)

                if entries.rank == 0:
                    await run(self.output.prepare)
                # Nobody writes before the leader has emptied the directory.
                await entries.barrier()
                writer = await run(self.output.writer, entries.rank)
                task = progress.add_task("Preprocessing", total=len(mine))

                async def write(index: int) -> None:
                    raw = await source.get(index)
                    if self.reassign_keys:
                        raw = raw | {"key": str(index)}
                    # A dict, which describe() lists field by field.
                    with dump_if_failed(logger, dict(raw)):
                        row = await payload(await self.process(raw))
                    with _key_hint():
                        await run(writer.write, row)
                    progress.advance(task)

                try:
                    await for_each(write, mine, limit=self.concurrency)
                finally:
                    await run(writer.close)
                # Every part is complete before the leader merges them.
                await entries.barrier()
                if entries.rank == 0:
                    with _key_hint():
                        published = await run(self.output.publish, self.metadata())
                    logger.info(
                        "Preprocessed %d rows from %d ranks into %s",
                        len(published),
                        entries.size,
                        self.output.path,
                    )


if __name__ == "__main__":
    import tempfile
    from collections.abc import Sequence
    from pathlib import Path

    import torch
    from PIL import Image
    from rich import print
    from torch import Tensor

    from flow_control.fc2 import register_builtins
    from flow_control.fc2.data.cache.reader import open_cache
    from flow_control.fc2.processors import base as processors
    from flow_control.fc2.processors.tasks.t2i import TextToImageProcessor
    from flow_control.fc2.processors.vaes.identity import IdentityVAE
    from flow_control.fc2.runtime import Runtime

    register_builtins()  # sources, tasks and the VAE register from their modules

    @processors.preset_registry.register("toy")
    class _Toy(processors.BasePreset):
        """Pixels as latents, a prompt's length as its embeddings."""

        type: Literal["toy"] = "toy"
        vae_scale_factor: int = 1
        latent_channels: int = 3
        multiple_of: int = 8
        default_resolution: tuple[int, int] = (8, 8)

        async def encode_prompt(
            self,
            prompt: str,
            images: Sequence[Tensor] = (),
            system_prompt: str | None = None,
        ) -> Row:
            return Row(prompt_embeds=torch.zeros(1, len(prompt), 4))

    def stored(directory: Path, name: str, **options: Any) -> list[dict[str, Any]]:
        """Preprocess three rows, two with the same source key, and read them back."""
        output = directory / name
        entry = Preprocess.model_validate(
            {
                "data": {
                    "type": "inline",
                    "attachment_dir": str(directory),
                    "data": [
                        {"key": "a", "clean_image": "0.png", "prompt": "tok, a cat"},
                        {"key": "a", "clean_image": "1.png", "prompt": "a dog"},
                        {
                            "key": "c",
                            "clean_image": "2.png",
                            "prompt": "a mug",
                            "guidance": 0,
                        },
                    ],
                },
                "processor": TextToImageProcessor(
                    preset=_Toy(), prepend_trigger_words="tok, "
                ),
                "output": {"path": str(output)},
                **options,
            }
        )
        vae = IdentityVAE(dtype="float32", scaling=1.0)
        Runtime(device="cpu", actors={"vae": vae}, entry=entry).run()
        cache = open_cache(output)
        rows = [cache.get(i) for i in range(len(cache))]
        assert cache.meta["mode"] == entry.processing_mode
        assert cache.meta["processor"]["prepend_trigger_words"] == "tok, "
        assert cache.meta["actors"] == {"vae": vae.model_dump(mode="json")}
        assert [e.cost for e in cache.entries] == [row["cost"] for row in rows]
        cache.close()
        return rows

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        generator = torch.Generator().manual_seed(0)
        for i, (h, w) in enumerate([(16, 24), (24, 16), (16, 16)]):
            pixels = torch.randint(0, 256, (h, w, 3), generator=generator)
            Image.fromarray(pixels.byte().numpy()).save(directory / f"{i}.png")

        try:
            stored(directory, "clash")
        except* ValueError as group:
            (error,) = group.exceptions
            assert "Duplicate cache key 'a'" in str(error), error
            assert "reassign_keys" in "".join(getattr(error, "__notes__", ())), error
        else:
            raise AssertionError("a repeated key must be rejected")
        assert not (directory / "clash" / "meta.json").exists()

        # Training rows: the prepared fields, with the effective prompt.
        rows = stored(directory, "training", reassign_keys=True)
        assert [row["key"] for row in rows] == ["0", "1", "2"]
        assert [row["image_size"] for row in rows] == [(16, 24), (24, 16), (16, 16)]
        assert rows[1]["prompt"] == "tok, a dog" and "clean_image" not in rows[1]
        assert set(rows[0]) == {
            "key",
            "cost",
            "image_size",
            "prompt",
            "prompt_embeds",
            "clean_latents",
        }
        assert rows[0]["cost"] == 16 * 24 // 4 + len("tok, a cat")
        assert rows[2]["guidance"] == 0
        # With the source fields beside them, prepared values still win.
        extra = stored(directory, "extra", reassign_keys=True, save_extra=True)
        assert extra[1]["prompt"] == "tok, a dog"
        assert extra[1]["clean_image"].shape == (1, 3, 24, 16)
        assert torch.equal(extra[1]["clean_latents"], rows[1]["clean_latents"])

        # Inference rows: only what the processor added or replaced, plus
        # key, cost and image_size. An unchanged prompt is a source field.
        rows = stored(
            directory, "inference", reassign_keys=True, processing_mode="inference"
        )
        assert set(rows[0]) == {"key", "cost", "image_size", "prompt_embeds"}
        assert set(rows[1]) == set(rows[0]) | {"prompt"}
        assert rows[1]["prompt"] == "tok, a dog" and rows[1]["image_size"] == (8, 8)
        assert rows[1]["cost"] == 16 + len("tok, a dog")
        assert rows[2]["guidance"] == 0
        rows = stored(
            directory,
            "inference-extra",
            reassign_keys=True,
            processing_mode="inference",
            save_extra=True,
        )
        assert rows[0]["prompt"] == "tok, a cat" and "clean_image" in rows[0]
        assert "clean_latents" not in rows[0]
    print("[green]training and inference rows, save_extra and reassign_keys ok[/green]")
