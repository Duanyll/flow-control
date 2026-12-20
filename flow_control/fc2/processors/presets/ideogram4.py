"""Ideogram 4 conventions: a 9.3B single-stream DiT, Qwen3-VL-8B features, the FLUX.2 VAE."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

from pydantic import Field, PositiveInt
from torch import Tensor

from flow_control.fc2.runtime import ActorName, Row

from ..base import BasePreset, preset_registry
from ..encoders.ideogram4 import Ideogram4Encoder
from ..vaes.ideogram4 import Ideogram4VAE


@preset_registry.register("ideogram4")
class Ideogram4Preset(BasePreset):
    """Prompts are the structured JSON captions the model was trained on (the
    official `docs/prompting.md`); plain text is out of distribution and no
    magic prompt runs here. The unconditional branch is a second transformer
    run image-only, so there is no negative prompt. Any multiple of 16 from
    256 to 2048 works; the native quality setting is 2048², the official
    default 1024².
    """

    type: Literal["ideogram4"] = "ideogram4"
    encoder: ActorName[Ideogram4Encoder] | None = Field(
        default="encoder", validate_default=True
    )
    vae: ActorName[Ideogram4VAE] = Field(default="vae", validate_default=True)

    latent_channels: PositiveInt = 32
    multiple_of: PositiveInt = 16
    total_pixels: int = 1024 * 1024

    task_defaults: ClassVar[Mapping[str, Any]] = {"save_negative": False}
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "encoder": {"type": "ideogram4_encoder"},
        "vae": {"type": "ideogram4_vae"},
    }

    async def encode_prompt(
        self,
        prompt: str,
        images: Sequence[Tensor] = (),
        system_prompt: str | None = None,
    ) -> Row:
        if self.encoder is None:
            raise ValueError(f"{type(self).__name__} needs encoder to encode a prompt")
        # The encoder reads text only, without a system prompt.
        return await self.encoder.get().encode(prompt)


if __name__ == "__main__":
    import torch
    from rich import print

    from flow_control.fc2.processors.tasks.t2i import TextToImageProcessor
    from flow_control.fc2.runtime import Entry, Runtime

    task = TextToImageProcessor.model_validate(
        {"preset": "ideogram4", "save_negative": True}
    )
    assert task.save_negative
    task = TextToImageProcessor.model_validate({"preset": "ideogram4"})
    preset = task.preset
    assert not task.save_negative and task.negative_prompt() is None
    assert preset.stride == 16 and preset.default_resolution == (1024, 1024)
    assert preset.noise((1024, 768), seed=0).shape == (1, 64 * 48, 128)
    # The release's components are the actors' defaults.
    assert Ideogram4Encoder.model_validate(preset.default_actors["encoder"]) == Ideogram4Encoder()  # fmt: skip
    assert Ideogram4VAE.model_validate(preset.default_actors["vae"]) == Ideogram4VAE()

    class _Encoder(Ideogram4Encoder):
        """The release's interface without its 16 GB of weights."""

        def load(self) -> None:
            self.install(torch.nn.Identity())

        async def conditions(
            self, prompt: str, images: tuple[Tensor, ...], system_prompt: str | None
        ) -> Row:
            assert not images and system_prompt is None
            return Row(prompt_embeds=torch.zeros(1, len(prompt), 8))

    class _Check(Entry):
        async def main(self) -> None:
            row = await task.prepare_inference_row(Row(prompt="a red fox"))
            assert row["image_size"] == (1024, 1024) and "negative" not in row
            assert row["prompt_embeds"].shape == (1, 9, 8)
            assert task.cost(row) == 64 * 64 + 9

    Runtime(device="cpu", actors={"encoder": _Encoder()}, entry=_Check()).run()
    print("[green]ideogram4 preset: geometry, task defaults, components, cost[/green]")
