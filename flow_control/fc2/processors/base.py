"""Tasks select row fields. Presets implement the conventions of a model release."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from functools import cache
from typing import Annotated, Any, ClassVar, Literal, Self

import torch
from pydantic import (
    Field,
    PositiveInt,
    SerializeAsAny,
    TypeAdapter,
    model_validator,
)
from torch import Tensor

from flow_control.fc2.llm import LLMClient
from flow_control.fc2.models.latents import pack, sample_posteriors, unpack
from flow_control.fc2.runtime import (
    ActorName,
    Binding,
    Config,
    Row,
    current,
    span,
    upload,
)
from flow_control.utils.registry import Registry, RegistryUnion
from flow_control.utils.resize import (
    ResolutionList,
    resize_to_closest_resolution,
    resize_to_multiple_of,
    resize_to_resolution,
)

from .prompts.enhance import chat
from .prompts.templates import PromptStr
from .vaes.base import VAE, PosteriorMode


def require(row: Row, *fields: str) -> None:
    """Raise, naming the row, when one of `fields` is missing or None."""
    missing = [name for name in fields if row.get(name) is None]
    if missing:
        raise ValueError(f"Row {row.get('key')!r} needs {', '.join(missing)}")


def _local(image: Tensor) -> Tensor:
    # Sources may store bf16. Promote before interpolation; the VAE casts
    # once. Resize locally: the bound VAE may have no device on this rank.
    return upload(image, current().world.device).float()


class BasePreset(Config, ABC):
    """Operations shared across image tasks using the same weights.

    A family declares its encoder bindings and overrides the defaults below.
    Geometry equals the DiT's. Tasks call these methods, not the bound actors.
    """

    vae: ActorName[VAE] = Field(default="vae", validate_default=True)

    vae_scale_factor: PositiveInt = 8
    patch_size: PositiveInt = 2
    latent_channels: PositiveInt = 16
    initial_noise_scale: float = 1.0
    """Start sampling below the training noise level when a release does."""

    resize_mode: Literal["list", "multiple_of"] = "multiple_of"
    preferred_resolutions: ResolutionList = []
    default_resolution: tuple[int, int] = (1024, 1024)
    """Height and width of an inference row that names no `image_size`."""
    multiple_of: PositiveInt = 32
    total_pixels: int = 0
    no_upscale: bool = False

    target_posterior: PosteriorMode = "distribution"
    """How `clean_latents` are stored."""
    condition_posterior: PosteriorMode = "mode"
    """How references, controls and other VAE-encoded conditions are stored."""

    task_defaults: ClassVar[Mapping[str, Any]] = {}
    """Values this release gives to task options the config leaves unset, such
    as `save_negative` for a model guided with true CFG. A task takes the keys
    it declares as fields; a key no registered task declares is rejected."""
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = {}
    """The actor declarations this release expects, by default binding name:
    which encoder and VAE, from which repository, with which options. A job's
    `actors` section states them; examples and checks copy them from here."""

    @model_validator(mode="after")
    def _check_resolutions(self) -> Self:
        if self.resize_mode == "list" and not self.preferred_resolutions:
            raise ValueError(
                f"{type(self).__name__} needs at least one preferred resolution"
            )
        for size in self.preferred_resolutions:
            self.check_size(size)
        return self

    # --------------------------------- Geometry --------------------------------- #

    @property
    def stride(self) -> int:
        """Pixels per latent token along one side."""
        return self.vae_scale_factor * self.patch_size

    def check_size(self, size: tuple[int, int]) -> None:
        if len(size) != 2 or any(
            not isinstance(n, int) or n <= 0 or n % self.stride for n in size
        ):
            raise ValueError(
                f"{type(self).__name__} needs height and width in positive multiples of {self.stride}, got {size!r}"
            )

    def tokens(self, size: tuple[int, int]) -> int:
        """Latent tokens of one image of this pixel size."""
        return (size[0] // self.stride) * (size[1] // self.stride)

    def cost(self, row: Row) -> int:
        """Tokens of one forward: the plan's sort key.

        The preset counts one image of `image_size` plus its own text
        representation. Tasks add what they append to the sequence: reference
        images, layers, tiles. A family whose text is not `prompt_embeds`
        overrides this and still counts only its text and that one image.
        """
        return self.tokens(row["image_size"]) + row["prompt_embeds"].shape[1]

    def noise(self, size: tuple[int, int], seed: int, frames: int = 1) -> Tensor:
        """Packed fp32 noise on the host, the same for a seed on every machine."""
        self.check_size(size)
        noise = torch.randn(
            1,
            frames * self.tokens(size),
            self.latent_channels * self.patch_size**2,
            generator=torch.Generator().manual_seed(seed),
            dtype=torch.float32,
            device="cpu",
        )
        return (
            noise if self.initial_noise_scale == 1 else noise * self.initial_noise_scale
        )

    # ---------------------------------- Images ---------------------------------- #

    def resize_image(self, image: Tensor) -> Tensor:
        """Fit a `[1, C, H, W]` image to a resolution this release accepts."""
        image = _local(image)
        if self.resize_mode == "list":
            return resize_to_closest_resolution(image, self.preferred_resolutions)
        return resize_to_multiple_of(
            image,
            multiple=self.multiple_of,
            pixels=self.total_pixels,
            no_upscale=self.no_upscale,
        )

    def resize_to(self, image: Tensor, size: tuple[int, int]) -> Tensor:
        """Center-crop a `[1, C, H, W]` image to the aspect ratio of `size`,
        then resize it to `size`: a condition image or mask that must match
        the generated one."""
        return resize_to_resolution(_local(image), size)

    def resize_reference_images(
        self, images: Sequence[Tensor], image_size: tuple[int, int]
    ) -> list[Tensor] | None:
        """A release with its own reference sizing returns the resized images.
        None leaves the choice to the task's `reference_image_resize_mode`."""
        return None

    async def encode_latents(
        self, image: Tensor, posterior: PosteriorMode = "mode"
    ) -> Tensor:
        """Packed `[1, tokens, D]` latents of a resized image, or `[2, tokens, D]`
        (mean, std) when the VAE keeps its posterior."""
        latents = await self.vae.get().encode(image, posterior)
        return pack(latents, self.patch_size)

    async def decode_latents(self, latents: Tensor, size: tuple[int, int]) -> Tensor:
        """`[frames, C, H, W]` pixels in `[0, 1]`. Packed latents longer than one
        image of `size` hold several frames, one after another."""
        grid = size[0] // self.vae_scale_factor, size[1] // self.vae_scale_factor
        vae = self.vae.get()
        frames = latents.unflatten(1, (-1, self.tokens(size))).unbind(1)
        async with asyncio.TaskGroup() as tasks:
            jobs = [
                tasks.create_task(vae.decode(unpack(frame, grid, self.patch_size)))
                for frame in frames
            ]
        images = [job.result() for job in jobs]
        return images[0] if len(images) == 1 else torch.cat(images)

    # ---------------------------------- Prompts --------------------------------- #

    @abstractmethod
    async def encode_prompt(
        self,
        prompt: str,
        images: Sequence[Tensor] = (),
        system_prompt: str | None = None,
    ) -> Row:
        """The condition fields this family's DiT reads for one prompt."""

    def enhance_input(self, prompt: str) -> str:
        """The user message an edit enhancer receives for `prompt`."""
        return prompt

    def encoder_configs(self) -> dict[str, Any]:
        """Include the declarations behind the bound actor names in cache metadata."""
        return {
            value.name: value.get().model_dump(mode="json")
            for key in type(self).model_fields
            if isinstance(value := getattr(self, key), Binding)
        }


preset_registry = Registry("fc2.preset", base=BasePreset)
Preset = SerializeAsAny[Annotated[BasePreset, RegistryUnion(preset_registry, "type")]]


@cache
def _preset_adapter() -> TypeAdapter[BasePreset]:
    return TypeAdapter(Preset)


class BaseProcessor(Config, ABC):
    """An image task with a selectable preset. All entry points see this interface."""

    preset: Preset
    llm: ActorName[LLMClient] | None = None
    """Captions training rows without a prompt and rewrites prompts on request."""
    encoder_prompt: PromptStr = ""
    """System prompt of encoders that read one."""
    save_negative: bool = False
    """Store the conditions of a negative prompt under `negative`, for CFG and
    conditioning dropout."""
    default_negative_prompt: str = " "
    """The negative prompt of training rows, and of requests without one."""

    posterior_fields: ClassVar[tuple[str, ...]] = ("clean_latents",)
    """Prepared fields that may hold a `[2, ...]` posterior. A tuple of tensors
    is drawn element by element."""

    @model_validator(mode="before")
    @classmethod
    def _release_defaults(cls, data: Any) -> Any:
        if not isinstance(data, Mapping) or "preset" not in data:
            return data
        preset = _preset_adapter().validate_python(data["preset"])
        known = set(cls.model_fields).union(
            *(task.model_fields for task in task_registry.members().values())
        )
        if unknown := [key for key in preset.task_defaults if key not in known]:
            tag = preset.model_dump(include={"type"}).get("type", type(preset).__name__)
            raise ValueError(
                f"Preset {tag!r} gives task_defaults {', '.join(map(repr, unknown))}, "
                "a field of no registered task"
            )
        defaults = {
            key: value
            for key, value in preset.task_defaults.items()
            if key in cls.model_fields
        }
        return {**defaults, **data, "preset": preset}

    @abstractmethod
    async def prepare_training_row(self, row: Row) -> Row:
        """Produce the same training example for immediate use or caching."""

    @abstractmethod
    async def prepare_inference_row(self, row: Row) -> Row:
        """Build conditions from a raw request, without sampling the initial noise."""

    async def prepare_row(self, row: Row, *, training: bool = False) -> Row:
        """Measure a whole preparation once, including any nested tiles."""
        with span("prepare"):
            if training:
                return await self.prepare_training_row(row)
            return await self.prepare_inference_row(row)

    def training_row(self, raw: Row, prepared: Row) -> Row:
        """Keep row-level model conditions when dropping training inputs."""
        return (
            prepared
            | raw.pick("guidance")
            | {"key": raw["key"], "cost": self.cost(prepared)}
        )

    def cost(self, row: Row) -> int:
        """Tokens of one forward on a prepared row. Tasks add what they append
        to the sequence."""
        return self.preset.cost(row)

    def resample(self, row: Row, generator: torch.Generator) -> Row:
        """Draw every stored posterior once. Call per use of a cached row, with
        a generator on the row's device keyed by the use."""
        return sample_posteriors(row, self.posterior_fields, generator)

    def initialize_latents(self, row: Row, seed: int) -> Row:
        return row | {"noisy_latents": self.preset.noise(row["image_size"], seed)}

    async def decode_output(self, latents: Tensor, row: Row) -> Row:
        """A temporary row with `clean_image` as `[1, C, H, W]` in `[0, 1]`, and
        whatever else the task produces beside it."""
        image = await self.preset.decode_latents(latents, row["image_size"])
        return Row(clean_image=image)

    def annotate_output(self, decoded: Row, row: Row) -> Tensor:
        """One preview image of a decoded row, for logs and reports."""
        return decoded["clean_image"]

    def negative_prompt(self, requested: str | None = None) -> str | None:
        """The negative prompt to encode: none without `save_negative`, else
        the request's, or `default_negative_prompt` when it is empty."""
        if not self.save_negative:
            return None
        return requested or self.default_negative_prompt

    async def encode_prompts(
        self,
        prompt: str,
        negative: str | None = None,
        images: Sequence[Tensor] = (),
        negative_images: Sequence[Tensor] = (),
    ) -> Row:
        """The preset's conditions of `prompt`, the prompt itself as `prompt`,
        and the conditions of `negative` under `negative` when there is one."""
        encode = self.preset.encode_prompt
        if negative is None:
            conditions = await encode(prompt, images, self.encoder_prompt)
            return conditions | {"prompt": prompt}
        async with asyncio.TaskGroup() as tasks:
            positive = tasks.create_task(encode(prompt, images, self.encoder_prompt))
            uncond = tasks.create_task(
                encode(negative, negative_images, self.encoder_prompt)
            )
        return positive.result() | {"prompt": prompt, "negative": uncond.result()}

    async def caption(self, row: Row, image: Tensor, instruction: str) -> str:
        """The row's prompt, or what `llm` answers to `instruction` about
        `image` when the row has none."""
        if (prompt := row.get("prompt")) is not None:
            return prompt
        if self.llm is None:
            raise ValueError(
                f"Row {row.get('key')!r} has no prompt. Set 'llm' to caption it."
            )
        return await self.chat_completion(instruction, (image,))

    async def chat_completion(
        self,
        prompt: str,
        images: Sequence[Tensor] = (),
        system_prompt: str = "You are a helpful assistant.",
    ) -> str:
        if self.llm is None:
            raise ValueError(
                f"{type(self).__name__} needs 'llm' to caption an image or rewrite a prompt"
            )
        return await chat(self.llm.get(), prompt, images, system_prompt)


task_registry = Registry("fc2.task", base=BaseProcessor)
Processor = SerializeAsAny[
    Annotated[BaseProcessor, RegistryUnion(task_registry, "task")]
]


if __name__ == "__main__":
    from rich import print

    # Run as a script, this file is a second copy of the module the package
    # imported. Register on the package's classes.
    from flow_control.fc2.processors import base as package

    @package.preset_registry.register("toy")
    class _ToyPreset(package.BasePreset):
        type: Literal["toy"] = "toy"
        vae_scale_factor: PositiveInt = 16
        latent_channels: PositiveInt = 3
        initial_noise_scale: float = 0.5
        task_defaults: ClassVar[Mapping[str, Any]] = {
            "save_negative": True,
            "max_reference_images": 3,
        }

        async def encode_prompt(
            self,
            prompt: str,
            images: Sequence[Tensor] = (),
            system_prompt: str | None = None,
        ) -> Row:
            return Row(prompt_embeds=torch.zeros(1, len(prompt), 4))

    class _ToyTask(package.BaseProcessor):
        task: Literal["toy"] = "toy"

        async def prepare_training_row(self, row: Row) -> Row:
            return row

        async def prepare_inference_row(self, row: Row) -> Row:
            return row

    @package.task_registry.register("toy_edit")
    class _ToyEdit(_ToyTask):
        task: Literal["toy_edit"] = "toy_edit"
        max_reference_images: int = 0

    # The release default fills an option the config leaves unset, an explicit
    # value wins, and a default for a field this task lacks is ignored when
    # another registered task declares it.
    task = _ToyTask.model_validate({"preset": "toy"})
    assert task.save_negative and not hasattr(task, "max_reference_images")
    assert _ToyEdit.model_validate({"preset": "toy"}).max_reference_images == 3

    @package.preset_registry.register("toy_typo")
    class _Typo(_ToyPreset):
        type: Literal["toy_typo"] = "toy_typo"
        task_defaults: ClassVar[Mapping[str, Any]] = {"max_refrence_images": 3}

    try:
        _ToyEdit.model_validate({"preset": "toy_typo"})
    except ValueError as error:
        assert "'toy_typo'" in str(error) and "'max_refrence_images'" in str(error)
    else:
        raise AssertionError("a task default no task declares must be rejected")
    explicit = _ToyTask.model_validate({"preset": "toy", "save_negative": False})
    assert not explicit.save_negative
    again = _ToyTask.model_validate(explicit.model_dump(mode="json"))
    assert again == explicit and isinstance(again.preset, _ToyPreset)
    assert _ToyTask(preset=_ToyPreset(multiple_of=64)).preset.multiple_of == 64

    preset = task.preset
    assert preset.stride == 32 and preset.tokens((64, 96)) == 6
    noise = preset.noise((64, 96), seed=3)
    assert noise.shape == (1, 6, 12) and noise.dtype == torch.float32
    assert torch.equal(noise, preset.noise((64, 96), seed=3))
    assert noise.std() < 0.75  # scaled by initial_noise_scale
    assert preset.noise((64, 96), seed=3, frames=2).shape == (1, 12, 12)
    row = Row(image_size=(64, 96), prompt_embeds=torch.zeros(1, 5, 4))
    assert task.cost(row) == 11
    stored = row | {"clean_latents": torch.ones(2, 6, 12), "other": torch.ones(2, 3)}
    drawn = task.resample(stored, torch.Generator().manual_seed(0))
    assert drawn["clean_latents"].shape == (1, 6, 12) and drawn["other"].shape == (2, 3)
    try:
        preset.noise((64, 100), seed=0)
    except ValueError as error:
        assert "multiples of 32" in str(error)
    else:
        raise AssertionError("a size off the token grid must be rejected")

    # FC1's negative rule: nothing without save_negative, an empty request
    # takes the default. Both prompts are encoded; only the positive is kept
    # as the effective prompt.
    assert explicit.negative_prompt("ugly") is None
    assert task.negative_prompt("ugly") == "ugly" and task.negative_prompt("") == " "
    text = asyncio.run(task.encode_prompts("a cat", task.negative_prompt("ugly")))
    assert text["prompt"] == "a cat" and text["prompt_embeds"].shape == (1, 5, 4)
    assert text["negative"]["prompt_embeds"].shape == (1, 4, 4)
    assert "prompt" not in text["negative"]
    assert "negative" not in asyncio.run(explicit.encode_prompts("a cat"))
    assert asyncio.run(task.caption(Row(key="k", prompt="p"), noise, "?")) == "p"
    for check in (
        lambda: asyncio.run(task.caption(Row(key="k7"), noise, "describe")),
        lambda: require(Row(key="k7", prompt=None), "prompt", "clean_image"),
    ):
        try:
            check()
        except ValueError as error:
            assert "'k7'" in str(error), error
        else:
            raise AssertionError("a missing field must name the row")
    print("[green]release defaults, geometry, noise, resample, prompts ok[/green]")
