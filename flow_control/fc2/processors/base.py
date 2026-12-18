"""Tasks select row fields. Presets implement the conventions of a model release."""

from abc import ABC, abstractmethod
from typing import Annotated, Any

from pydantic import SerializeAsAny
from torch import Tensor

from flow_control.fc2.runtime import Binding, Config, Row
from flow_control.utils.registry import Registry, RegistryUnion


class BasePreset(Config, ABC):
    """Operations shared across image tasks using the same weights."""

    @abstractmethod
    async def encode_prompt(self, prompt: str) -> Row: ...

    @abstractmethod
    async def encode_image(self, image: Tensor) -> Row:
        """Resize and encode pixels, returning clean_latents and image_size."""

    @abstractmethod
    def cost(self, row: Row) -> int: ...

    @abstractmethod
    def noise(self, size: tuple[int, int], seed: int) -> Tensor: ...

    @abstractmethod
    async def decode_image(self, latents: Tensor, size: tuple[int, int]) -> Tensor: ...

    def encoder_configs(self) -> dict[str, Any]:
        """Include the declarations behind the bound actor names in cache metadata."""
        return {
            value.name: value.get().model_dump(mode="json")
            for key in type(self).model_fields
            if isinstance(value := getattr(self, key), Binding)
        }


preset_registry = Registry("fc2.preset", base=BasePreset)
Preset = SerializeAsAny[Annotated[BasePreset, RegistryUnion(preset_registry, "type")]]


class BaseProcessor(Config, ABC):
    """An image task with a selectable preset. All entry points see this interface."""

    preset: Preset

    @abstractmethod
    async def prepare_training_row(self, row: Row) -> Row:
        """Produce the same training example for immediate use or caching."""

    @abstractmethod
    async def prepare_inference_row(self, row: Row) -> Row:
        """Build conditions from a raw request, without sampling the initial noise."""

    def initialize_latents(self, row: Row, seed: int) -> Row:
        return row | {"noisy_latents": self.preset.noise(row["image_size"], seed)}

    async def decode_output(self, latents: Tensor, row: Row) -> Tensor:
        return await self.preset.decode_image(latents, row["image_size"])


task_registry = Registry("fc2.task", base=BaseProcessor)
Processor = SerializeAsAny[
    Annotated[BaseProcessor, RegistryUnion(task_registry, "task")]
]
