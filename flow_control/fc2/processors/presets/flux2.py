"""FLUX.2 dev and klein conventions: 32 latent channels, any size in multiples of 32."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

from pydantic import Field, PositiveInt
from torch import Tensor

from flow_control.fc2.runtime import ActorName, Row
from flow_control.utils.resize import ResolutionList

from ..base import BasePreset, preset_registry
from ..encoders.flux2 import Mistral3Encoder
from ..encoders.qwen3 import Qwen3Encoder
from ..prompts.templates import (
    DEFAULT_T2I_ENHANCE,
    DEFAULT_TIE_ENHANCE,
    register_prompt,
)
from ..vaes.flux2 import Flux2VAE
from .flux1 import FLUX1_RESOLUTIONS

FLUX2_ENCODER = register_prompt(
    "flux2_encoder",
    """You are an AI that reasons about image descriptions. You give structured responses focusing on object relationships, object
attribution and actions without speculation.""",
)
# The generic enhancers are FLUX.2's; configs may name them either way.
register_prompt("flux2_t2i_enhance", DEFAULT_T2I_ENHANCE)
register_prompt("flux2_tie_enhance", DEFAULT_TIE_ENHANCE)


def _klein_encoder(repository: str) -> dict[str, Any]:
    """Qwen3 of a klein release: three hidden layers, every padded position."""
    return {
        "type": "qwen3",
        "loader": {"pretrained_model_id": repository, "subfolder": "text_encoder"},
        "hidden_state_layers": [9, 18, 27],
        "enable_thinking": False,
        "keep_padding_tokens": True,
    }


@preset_registry.register("flux2")
class Flux2Preset(BasePreset):
    """FLUX.2-dev with its Mistral3 encoder. Every size from about 0.1 to 2
    megapixels works."""

    type: Literal["flux2"] = "flux2"
    encoder: ActorName[Mistral3Encoder] | None = Field(
        default="encoder", validate_default=True
    )
    vae: ActorName[Flux2VAE] = Field(default="vae", validate_default=True)

    latent_channels: PositiveInt = 32
    preferred_resolutions: ResolutionList = FLUX1_RESOLUTIONS

    task_defaults: ClassVar[Mapping[str, Any]] = {
        "encoder_prompt": FLUX2_ENCODER,
        "default_negative_prompt": "",
        "save_negative": False,
        "max_reference_images": 10,
        "t2i_enhance_prompt": DEFAULT_T2I_ENHANCE,
        "tie_enhance_prompt": DEFAULT_TIE_ENHANCE,
    }
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "encoder": {"type": "mistral3"},
        "vae": {"type": "flux2_vae"},
    }

    async def encode_prompt(
        self,
        prompt: str,
        images: Sequence[Tensor] = (),
        system_prompt: str | None = None,
    ) -> Row:
        if self.encoder is None:
            raise ValueError(f"{type(self).__name__} needs encoder to encode a prompt")
        return await self.encoder.get().encode(prompt, tuple(images), system_prompt)


@preset_registry.register("flux2_klein_9b")
class Flux2Klein9BPreset(Flux2Preset):
    """FLUX.2 klein 9B and its base model, with their Qwen3 encoder. The
    encoder reads no system prompt."""

    type: Literal["flux2_klein_9b"] = "flux2_klein_9b"
    encoder: ActorName[Qwen3Encoder] | None = Field(
        default="encoder", validate_default=True
    )
    task_defaults: ClassVar[Mapping[str, Any]] = {
        **Flux2Preset.task_defaults,
        "encoder_prompt": "",
    }
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "encoder": _klein_encoder("black-forest-labs/FLUX.2-klein-9B"),
        "vae": {"type": "flux2_vae"},
    }


@preset_registry.register("flux2_klein_4b")
class Flux2Klein4BPreset(Flux2Klein9BPreset):
    """FLUX.2 klein 4B and its base model."""

    type: Literal["flux2_klein_4b"] = "flux2_klein_4b"
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "encoder": _klein_encoder("black-forest-labs/FLUX.2-klein-4B"),
        "vae": {"type": "flux2_vae"},
    }


if __name__ == "__main__":
    import torch
    from rich import print

    from flow_control.fc2.processors.prompts.templates import parse_prompt
    from flow_control.fc2.processors.tasks import t2i, tie
    from flow_control.fc2.runtime import Entry, Runtime, actor_registry

    assert parse_prompt("@flux2_encoder") == FLUX2_ENCODER
    assert parse_prompt("@flux2_tie_enhance") == parse_prompt("@default_tie_enhance")
    tasks = (t2i.TextToImageProcessor, tie.TIEProcessor)
    for tag, prompt in (("flux2", FLUX2_ENCODER), ("flux2_klein_9b", ""), ("flux2_klein_4b", "")):  # fmt: skip
        # Every task takes the defaults it declares; an explicit value wins.
        for cls in tasks:
            task = cls.model_validate({"preset": tag})
            assert task.encoder_prompt == prompt and task.default_negative_prompt == ""
            assert not task.save_negative
            explicit = cls.model_validate({"preset": tag, "encoder_prompt": "x"})
            assert explicit.encoder_prompt == "x"
        assert tie.TIEProcessor.model_validate({"preset": tag}).max_reference_images == 10  # fmt: skip
        assert t2i.TextToImageProcessor.model_validate({"preset": tag}).t2i_enhance_prompt == DEFAULT_T2I_ENHANCE  # fmt: skip
        # The default components parse as actor declarations.
        preset = preset_registry.members()[tag]()
        actors = {
            name: actor_registry.members()[config["type"]].model_validate(config)
            for name, config in preset.default_actors.items()
        }
        dumped = actors["encoder"].model_dump()
        if tag == "flux2":
            assert isinstance(actors["encoder"], Mistral3Encoder)
            assert dumped["hidden_state_layers"] == (10, 20, 30)
        else:
            assert isinstance(actors["encoder"], Qwen3Encoder)
            repository = dumped["loader"]["pretrained_model_id"]
            assert repository.endswith(tag.removeprefix("flux2_klein_").upper())
            assert dumped["hidden_state_layers"] == (9, 18, 27)
            assert dumped["keep_padding_tokens"] and not dumped["enable_thinking"]
        assert isinstance(actors["vae"], Flux2VAE)

    class _Geometry(Entry):
        async def main(self) -> None:
            # Any size in multiples of 32, the image's own unless total_pixels.
            preset = Flux2Klein4BPreset()
            assert preset.resize_image(torch.rand(1, 3, 450, 800)).shape[2:] == (448, 800)  # fmt: skip
            assert preset.noise((64, 96), seed=0).shape == (1, 24, 128)
            sized = Flux2Preset(total_pixels=1024 * 1024)
            size = sized.resize_image(torch.rand(1, 3, 450, 800)).shape[2:]
            assert size[0] % 32 == 0 and size[1] % 32 == 0
            assert abs(size[0] * size[1] / 1024**2 - 1) < 0.1, size

    Runtime(actors={}, entry=_Geometry(), device="cpu").run()
    print("[green]flux2 presets: task defaults, default actors, geometry ok[/green]")
