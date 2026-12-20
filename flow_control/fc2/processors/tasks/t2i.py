"""Text to image: a prompt, and for training the image it describes."""

import asyncio
from typing import Literal

from flow_control.fc2.runtime import Row

from ..base import BaseProcessor, task_registry


@task_registry.register("t2i")
class TextToImageProcessor(BaseProcessor):
    task: Literal["t2i"] = "t2i"
    save_negative: bool = False
    default_negative_prompt: str = " "
    prepend_trigger_words: str = ""

    def _prompt(self, row: Row) -> str:
        prompt = row.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError(f"Missing text prompt for row {row['key']!r}")
        if not prompt.startswith(self.prepend_trigger_words):
            prompt = self.prepend_trigger_words + prompt

        return prompt

    async def _conditions(self, prompt: str, negative: str | None) -> Row:
        if negative is None and self.save_negative:
            negative = self.default_negative_prompt
        if negative is None:
            return await self.preset.encode_prompt(prompt)

        async with asyncio.TaskGroup() as tasks:
            positive = tasks.create_task(self.preset.encode_prompt(prompt))
            uncond = tasks.create_task(self.preset.encode_prompt(negative))
        return positive.result() | {"negative": uncond.result()}

    async def prepare_training_row(self, row: Row) -> Row:
        prompt = self._prompt(row)
        if "clean_image" not in row:
            raise ValueError(f"Training row {row['key']!r} needs a clean_image")
        preset = self.preset
        image = preset.resize_image(row["clean_image"])
        async with asyncio.TaskGroup() as tasks:
            latents = tasks.create_task(
                preset.encode_latents(image, preset.target_posterior)
            )
            text = tasks.create_task(
                self._conditions(prompt, row.get("negative_prompt"))
            )
        encoded = Row(
            image_size=tuple(image.shape[-2:]), clean_latents=latents.result()
        )
        encoded = encoded | text.result()
        return encoded | {"key": row["key"], "cost": self.cost(encoded)}

    async def prepare_inference_row(self, row: Row) -> Row:
        if "image_size" not in row:
            raise ValueError(
                f"Sampling row {row['key']!r} needs image_size=(height, width)"
            )
        conditions = await self._conditions(
            self._prompt(row), row.get("negative_prompt")
        )
        return row | conditions
