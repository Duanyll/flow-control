"""Krea 2 Raw and Turbo conventions: stacked Qwen3-VL text with its mask, the
Qwen-Image VAE shipped in each release, multiples of 32 near 1 MP."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

from pydantic import Field
from torch import Tensor

from flow_control.fc2.models.arch.krea2 import KREA2_RAW, KREA2_TURBO
from flow_control.fc2.runtime import ActorName, Row

from ..base import BasePreset, preset_registry
from ..encoders.krea2 import Qwen3VLEncoder
from ..vaes.qwen import QwenImageVAE


def _components(repository: str) -> dict[str, dict[str, Any]]:
    """The text encoder (its tokenizer beside it) and the VAE of one release."""
    return {
        "encoder": {
            "type": "qwen3vl",
            "loader": {"pretrained_model_id": repository, "subfolder": "text_encoder"},
        },
        "vae": {
            "type": "qwen_vae",
            "loader": {"pretrained_model_id": repository, "subfolder": "vae"},
        },
    }


@preset_registry.register("krea2_raw")
class Krea2RawPreset(BasePreset):
    """Krea 2 Raw (undistilled): true CFG against the empty prompt."""

    type: Literal["krea2_raw"] = "krea2_raw"
    encoder: ActorName[Qwen3VLEncoder] | None = Field(
        default="encoder", validate_default=True
    )
    vae: ActorName[QwenImageVAE] = Field(default="vae", validate_default=True)

    total_pixels: int = 1024 * 1024

    task_defaults: ClassVar[Mapping[str, Any]] = {
        "encoder_prompt": "",
        "default_negative_prompt": "",
        "save_negative": True,
    }
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = _components(KREA2_RAW)

    async def encode_prompt(
        self,
        prompt: str,
        images: Sequence[Tensor] = (),
        system_prompt: str | None = None,
    ) -> Row:
        if self.encoder is None:
            raise ValueError(f"{type(self).__name__} needs encoder to encode a prompt")
        # The encoder reads text only, under its own system prompt.
        return await self.encoder.get().encode(prompt, (), system_prompt)


@preset_registry.register("krea2_turbo")
class Krea2TurboPreset(Krea2RawPreset):
    """Krea 2 Turbo (8-step distilled): guidance-free, no negative."""

    type: Literal["krea2_turbo"] = "krea2_turbo"
    task_defaults: ClassVar[Mapping[str, Any]] = {
        **Krea2RawPreset.task_defaults,
        "save_negative": False,
    }
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = _components(KREA2_TURBO)


if __name__ == "__main__":
    import torch
    from rich import print

    from flow_control.fc2.processors.tasks import t2i
    from flow_control.fc2.runtime import Entry, Runtime, actor_registry

    for tag, negative, repository in (
        ("krea2_raw", True, KREA2_RAW),
        ("krea2_turbo", False, KREA2_TURBO),
    ):
        # The task takes the release's defaults; an explicit value wins.
        validate = t2i.TextToImageProcessor.model_validate
        task = validate({"preset": tag})
        assert task.save_negative == negative and task.default_negative_prompt == ""
        explicit = validate({"preset": tag, "save_negative": not negative})
        assert explicit.save_negative != negative
        # The default components parse as actor declarations of this release.
        preset = preset_registry.members()[tag]()
        encoder, vae = (
            actor_registry.members()[config["type"]].model_validate(config)
            for config in (preset.default_actors[k] for k in ("encoder", "vae"))
        )
        assert isinstance(encoder, Qwen3VLEncoder) and isinstance(vae, QwenImageVAE)
        assert encoder.loader.pretrained_model_id == repository
        assert vae.loader.pretrained_model_id == repository
        assert vae.loader.subfolder == "vae" and vae.loader.dtype == torch.bfloat16

    class _Geometry(Entry):
        async def main(self) -> None:
            preset = Krea2TurboPreset()
            # Multiples of 32 at about 1 MP, upscaled when smaller.
            size = preset.resize_image(torch.rand(1, 3, 450, 800)).shape[2:]
            assert size[0] % 32 == 0 and size[1] % 32 == 0 and size[1] > 1.7 * size[0]
            assert abs(size[0] * size[1] / 1024**2 - 1) < 0.05, size
            assert preset.noise((64, 96), seed=0).shape == (1, 24, 64)
            row = Row(image_size=(64, 96), prompt_embeds=torch.zeros(1, 512, 12, 8))
            assert preset.cost(row) == 24 + 512

    Runtime(actors={}, entry=_Geometry(), device="cpu").run()
    print("[green]krea2 presets: task defaults, default actors, geometry ok[/green]")
