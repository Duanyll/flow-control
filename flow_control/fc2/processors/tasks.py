"""Pure row programs. The task selects fields, the preset knows the model family."""

import asyncio
from typing import Annotated, Literal

from pydantic import SerializeAsAny

from flow_control.fc2.runtime import Config, Row
from flow_control.utils.registry import Registry, RegistryUnion

from .presets import Preset


class BaseTask(Config):
    preset: Preset

    async def __call__(self, row: Row) -> Row:
        raise NotImplementedError


task_registry = Registry("fc2.task", base=BaseTask)
Processor = SerializeAsAny[Annotated[BaseTask, RegistryUnion(task_registry, "task")]]


@task_registry.register("t2i")
class T2I(BaseTask):
    task: Literal["t2i"] = "t2i"
    save_negative: bool = False
    default_negative_prompt: str = " "
    prepend_trigger_words: str = ""

    async def __call__(self, row: Row) -> Row:
        prompt = row.get("prompt")
        if prompt is None:
            raise ValueError(f"Missing prompt for training image {row['key']!r}")
        if not prompt.startswith(self.prepend_trigger_words):
            prompt = self.prepend_trigger_words + prompt

        async with asyncio.TaskGroup() as tasks:
            image = tasks.create_task(self.preset.encode_image(row["clean_image"]))
            text = tasks.create_task(self.preset.encode_prompt(prompt))
            negative = (
                tasks.create_task(
                    self.preset.encode_prompt(self.default_negative_prompt)
                )
                if self.save_negative
                else None
            )

        encoded = image.result() | text.result()
        if negative is not None:
            encoded = encoded | {"negative": negative.result()}
        return encoded | {"key": row["key"], "cost": self.preset.cost(encoded)}
