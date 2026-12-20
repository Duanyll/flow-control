"""Text to image guided by a control image of the same size, such as edges or depth."""

import asyncio
from typing import ClassVar, Literal

from flow_control.fc2.runtime import Row

from ..base import BaseProcessor, require, task_registry
from ..prompts.templates import DEFAULT_T2I_CAPTION, PromptStr


@task_registry.register("t2i_control")
class TextToImageControlProcessor(BaseProcessor):
    """`control_latents` encode the control image with `condition_posterior`.
    A training row brings its control image; it is fit to the clean image."""

    task: Literal["t2i_control"] = "t2i_control"
    caption_prompt: PromptStr = DEFAULT_T2I_CAPTION
    """What `llm` is asked about a training image that comes without a prompt."""
    posterior_fields: ClassVar[tuple[str, ...]] = ("clean_latents", "control_latents")

    async def prepare_training_row(self, row: Row) -> Row:
        require(row, "clean_image", "control_image")
        preset = self.preset
        image = preset.resize_image(row["clean_image"])
        size = (image.shape[2], image.shape[3])
        control = preset.resize_to(row["control_image"], size)
        prompt = await self.caption(row, image, self.caption_prompt)
        async with asyncio.TaskGroup() as tasks:
            clean = tasks.create_task(
                preset.encode_latents(image, preset.target_posterior)
            )
            latents = tasks.create_task(
                preset.encode_latents(control, preset.condition_posterior)
            )
            conditions = tasks.create_task(
                self.encode_prompts(prompt, self.negative_prompt())
            )
        prepared = conditions.result() | {
            "image_size": size,
            "clean_latents": clean.result(),
            "control_latents": latents.result(),
        }
        return prepared | {"key": row["key"], "cost": self.cost(prepared)}

    async def prepare_inference_row(self, row: Row) -> Row:
        """The control image decides the size. The row keeps it resized."""
        require(row, "prompt", "control_image")
        preset = self.preset
        control = preset.resize_image(row["control_image"])
        async with asyncio.TaskGroup() as tasks:
            latents = tasks.create_task(
                preset.encode_latents(control, preset.condition_posterior)
            )
            conditions = tasks.create_task(
                self.encode_prompts(
                    row["prompt"], self.negative_prompt(row.get("negative_prompt"))
                )
            )
        return (
            row
            | conditions.result()
            | {
                "control_image": control,
                "image_size": (control.shape[2], control.shape[3]),
                "control_latents": latents.result(),
            }
        )
