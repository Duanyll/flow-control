"""Cosmos3 text-to-image conventions: Nano, Edge and Super-Text2Image.

`prompt_embeds` holds token ids, not embeddings (see `Cosmos3Encoder`). The
prompts are meant to be JSON-upsampled captions; short benchmark prompts are
out of distribution.
"""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

from pydantic import Field, PositiveInt
from torch import Tensor

from flow_control.fc2.runtime import ActorName, Row

from ..base import BasePreset, preset_registry
from ..encoders.cosmos3 import Cosmos3Encoder
from ..vaes.qwen import Cosmos3VAE


def _components(repository: str, **encoder: Any) -> dict[str, dict[str, Any]]:
    """The tokenizer and the VAE of one release's repository."""
    return {
        "encoder": {
            "type": "cosmos3_encoder",
            "loader": {
                "pretrained_model_id": repository,
                "subfolder": "text_tokenizer",
            },
            **encoder,
        },
        "vae": {
            "type": "cosmos3_vae",
            "loader": {"pretrained_model_id": repository, "subfolder": "vae"},
        },
    }


@preset_registry.register("cosmos3_nano")
class Cosmos3NanoPreset(BasePreset):
    """Cosmos3-Nano (16B)."""

    type: Literal["cosmos3_nano"] = "cosmos3_nano"
    encoder: ActorName[Cosmos3Encoder] | None = Field(
        default="encoder", validate_default=True
    )
    vae: ActorName[Cosmos3VAE] = Field(default="vae", validate_default=True)

    vae_scale_factor: PositiveInt = 16
    latent_channels: PositiveInt = 48
    # A 16x VAE and 2x2 latent patches: multiples of 32 keep the token grid
    # exact, where the upstream pipeline zero-pads.
    multiple_of: PositiveInt = 32
    default_resolution: tuple[int, int] = (1024, 1024)
    total_pixels: int = 1024 * 1024

    task_defaults: ClassVar[Mapping[str, Any]] = {
        # Cosmos3 runs true CFG (4.0 for Text2Image, 6.0 elsewhere).
        "save_negative": True,
        "default_negative_prompt": "",
    }
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = _components(
        "nvidia/Cosmos3-Nano"
    )

    async def encode_prompt(
        self,
        prompt: str,
        images: Sequence[Tensor] = (),
        system_prompt: str | None = None,
    ) -> Row:
        if self.encoder is None:
            raise ValueError(f"{type(self).__name__} needs encoder to encode a prompt")
        # An empty system prompt takes the checkpoint's own.
        return await self.encoder.get().encode(prompt, (), system_prompt)


@preset_registry.register("cosmos3_edge")
class Cosmos3EdgePreset(Cosmos3NanoPreset):
    """Cosmos3-Edge (4B). Only 256p and 480p; no system prompt by default."""

    type: Literal["cosmos3_edge"] = "cosmos3_edge"
    default_resolution: tuple[int, int] = (480, 832)
    total_pixels: int = 832 * 480
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = _components(
        "nvidia/Cosmos3-Edge", use_system_prompt=False
    )


@preset_registry.register("cosmos3_super_t2i")
class Cosmos3SuperText2ImagePreset(Cosmos3NanoPreset):
    """Cosmos3-Super-Text2Image (64B), the text-to-image post-trained expert."""

    type: Literal["cosmos3_super_t2i"] = "cosmos3_super_t2i"
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = _components(
        "nvidia/Cosmos3-Super-Text2Image"
    )


if __name__ == "__main__":
    import torch
    from rich import print

    from flow_control.fc2.processors.tasks.t2i import TextToImageProcessor
    from flow_control.fc2.runtime import Entry, Runtime

    expected = {
        "cosmos3_nano": ("nvidia/Cosmos3-Nano", True, (1024, 1024)),
        "cosmos3_edge": ("nvidia/Cosmos3-Edge", False, (480, 832)),
        "cosmos3_super_t2i": ("nvidia/Cosmos3-Super-Text2Image", True, (1024, 1024)),
    }
    for tag, (repository, system, resolution) in expected.items():
        task = TextToImageProcessor.model_validate({"preset": tag})
        preset = task.preset
        # True CFG with an empty negative prompt; an empty system prompt
        # leaves the encoder's default.
        assert task.save_negative and task.negative_prompt() == ""
        assert task.encoder_prompt == ""
        assert preset.stride == 32 and preset.default_resolution == resolution
        assert preset.noise(resolution, seed=0).shape == (1, preset.tokens(resolution), 192)  # fmt: skip
        # The release's components parse as actor declarations.
        encoder = Cosmos3Encoder.model_validate(preset.default_actors["encoder"])
        vae = Cosmos3VAE.model_validate(preset.default_actors["vae"])
        assert encoder.loader.pretrained_model_id == repository
        assert vae.loader.pretrained_model_id == repository
        assert encoder.use_system_prompt == system
    # Nano's components are the actors' defaults.
    assert Cosmos3Encoder.model_validate(Cosmos3NanoPreset.default_actors["encoder"]) == Cosmos3Encoder()  # fmt: skip
    assert Cosmos3VAE.model_validate(Cosmos3NanoPreset.default_actors["vae"]) == Cosmos3VAE()  # fmt: skip

    class _Check(Entry):
        async def main(self) -> None:
            preset = Cosmos3EdgePreset()
            row = await preset.encode_prompt("a red fox", system_prompt="")
            ids = row["prompt_embeds"]
            assert set(row) == {"prompt_embeds"} and ids.dtype == torch.long
            # One 480 x 832 image is 15 x 26 tokens, plus the ids.
            cost = preset.cost(row | {"image_size": (480, 832)})
            assert cost == 15 * 26 + ids.shape[1], cost

    Runtime(
        device="cpu",
        actors={
            "encoder": Cosmos3Encoder.model_validate(
                Cosmos3EdgePreset.default_actors["encoder"]
            )
        },
        entry=_Check(),
    ).run()
    print("[green]cosmos3 presets: task defaults, geometry, components, cost[/green]")
