"""Stable Diffusion 3.5 Medium: three text encoders fused into two conditions."""

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

import torch
import torch.nn.functional as F
from pydantic import Field, PositiveInt
from torch import Tensor

from flow_control.fc2.runtime import ActorName, Row, current

from ..base import BasePreset, preset_registry
from ..encoders.clip_t5 import T5TextEncoder
from ..encoders.sd3 import Sd3ClipEncoder
from ..vaes.flux1 import Flux1VAE

SD35_MEDIUM = "stabilityai/stable-diffusion-3.5-medium"


@preset_registry.register("sd35_medium")
class Sd35MediumPreset(BasePreset):
    """`prompt_embeds` is CLIP-L's and CLIP-G's hidden states side by side,
    zero-padded to T5's width, followed on the token axis by T5's;
    `pooled_prompt_embeds` is CLIP-L's and CLIP-G's pooled outputs side by
    side. The encoders read neither a system prompt nor images. The VAE is
    FLUX.1's class with this release's weights, shift and scale."""

    type: Literal["sd35_medium"] = "sd35_medium"
    t5: ActorName[T5TextEncoder] | None = Field(default="t5", validate_default=True)
    clip_l: ActorName[Sd3ClipEncoder] | None = Field(
        default="clip_l", validate_default=True
    )
    clip_g: ActorName[Sd3ClipEncoder] | None = Field(
        default="clip_g", validate_default=True
    )
    vae: ActorName[Flux1VAE] = Field(default="vae", validate_default=True)

    multiple_of: PositiveInt = 64
    total_pixels: int = 1024 * 1024

    task_defaults: ClassVar[Mapping[str, Any]] = {
        "encoder_prompt": "",
        "default_negative_prompt": "",
        "save_negative": True,
    }
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "t5": {
            "type": "t5",
            "loader": {
                "pretrained_model_id": SD35_MEDIUM,
                "subfolder": "text_encoder_3",
            },
            "tokenizer_subfolder": "tokenizer_3",
            "max_length": 256,
        },
        "clip_l": {"type": "sd3_clip"},
        "clip_g": {
            "type": "sd3_clip",
            "loader": {
                "pretrained_model_id": SD35_MEDIUM,
                "subfolder": "text_encoder_2",
            },
            "tokenizer_subfolder": "tokenizer_2",
        },
        "vae": {
            "type": "flux1_vae",
            "loader": {"pretrained_model_id": SD35_MEDIUM, "subfolder": "vae"},
        },
    }

    async def encode_prompt(
        self,
        prompt: str,
        images: Sequence[Tensor] = (),
        system_prompt: str | None = None,
    ) -> Row:
        if self.t5 is None or self.clip_l is None or self.clip_g is None:
            raise ValueError("SD3.5 needs t5, clip_l and clip_g to encode a raw prompt")
        async with asyncio.TaskGroup() as tasks:
            jobs = [
                tasks.create_task(encoder.get().encode(prompt))
                for encoder in (self.t5, self.clip_l, self.clip_g)
            ]
        # A remote encoder's fields arrive on the host.
        device = current().world.device
        t5, clip_l, clip_g = (job.result().to(device) for job in jobs)
        text = t5["prompt_embeds"]
        clip = torch.cat([clip_l["prompt_embeds"], clip_g["prompt_embeds"]], dim=-1)
        clip = F.pad(clip, (0, text.shape[-1] - clip.shape[-1]))
        pooled = [clip_l["pooled_prompt_embeds"], clip_g["pooled_prompt_embeds"]]
        return Row(
            prompt_embeds=torch.cat([clip, text], dim=-2),
            pooled_prompt_embeds=torch.cat(pooled, dim=-1),
        )


if __name__ == "__main__":
    from rich import print
    from torch import nn

    from flow_control.fc2.processors.tasks import t2i, tie
    from flow_control.fc2.runtime import Entry, Runtime, actor_registry

    for cls in (t2i.TextToImageProcessor, tie.TIEProcessor):
        # Every task takes the defaults it declares; an explicit value wins.
        task = cls.model_validate({"preset": "sd35_medium"})
        assert task.save_negative and task.default_negative_prompt == ""
        assert task.encoder_prompt == "" and task.negative_prompt() == ""
        assert not cls.model_validate({"preset": "sd35_medium", "save_negative": False}).save_negative  # fmt: skip
    # The default components parse as actor declarations.
    actors = {
        name: actor_registry.members()[config["type"]].model_validate(config)
        for name, config in Sd35MediumPreset.default_actors.items()
    }
    dumps = {name: actor.model_dump() for name, actor in actors.items()}
    assert dumps["t5"]["loader"]["subfolder"] == "text_encoder_3"
    assert dumps["t5"]["tokenizer_subfolder"] == "tokenizer_3"
    assert dumps["t5"]["max_length"] == 256
    assert dumps["clip_l"]["loader"]["subfolder"] == "text_encoder"
    assert dumps["clip_g"]["loader"]["subfolder"] == "text_encoder_2"
    assert dumps["clip_g"]["tokenizer_subfolder"] == "tokenizer_2"
    assert {d["loader"]["pretrained_model_id"] for d in dumps.values()} == {SD35_MEDIUM}

    # Sequence length, width and pooled width of each fake encoder.
    widths = {"t5": (5, 12, 0), "clip_l": (7, 2, 3), "clip_g": (7, 4, 4)}

    def fake(name: str, prompt: str) -> Row:
        length, width, pooled = widths[name]
        rng = torch.Generator().manual_seed(len(prompt) + width)
        fields = Row(prompt_embeds=torch.randn(1, length, width, generator=rng))
        if pooled:
            return fields | {"pooled_prompt_embeds": torch.randn(1, pooled, generator=rng)}  # fmt: skip
        return fields

    class _T5(T5TextEncoder):
        def load(self) -> None:
            self.install(nn.Identity())

        async def conditions(
            self, prompt: str, images: tuple[Tensor, ...], system_prompt: str | None
        ) -> Row:
            return fake(self.name, prompt)

    class _Clip(Sd3ClipEncoder):
        def load(self) -> None:
            self.install(nn.Identity())

        async def conditions(
            self, prompt: str, images: tuple[Tensor, ...], system_prompt: str | None
        ) -> Row:
            return fake(self.name, prompt)

    class _Check(Entry):
        async def main(self) -> None:
            preset = Sd35MediumPreset()
            fused = await preset.encode_prompt("a red fox")
            t5, clip_l, clip_g = (fake(name, "a red fox") for name in widths)
            embeds, pooled = fused["prompt_embeds"], fused["pooled_prompt_embeds"]
            assert embeds.shape == (1, 7 + 5, 12) and pooled.shape == (1, 3 + 4)
            assert torch.equal(embeds[:, :7, :2], clip_l["prompt_embeds"])
            assert torch.equal(embeds[:, :7, 2:6], clip_g["prompt_embeds"])
            assert not embeds[:, :7, 6:].any()
            assert torch.equal(embeds[:, 7:], t5["prompt_embeds"])
            assert torch.equal(pooled[:, :3], clip_l["pooled_prompt_embeds"])
            assert torch.equal(pooled[:, 3:], clip_g["pooled_prompt_embeds"])
            # The release geometry: multiples of 64 around one megapixel.
            image = torch.rand(1, 3, 450, 800)
            assert preset.resize_image(image).shape[2:] == (768, 1344)

    Runtime(
        actors={"t5": _T5(), "clip_l": _Clip(), "clip_g": _Clip()},
        entry=_Check(),
        device="cpu",
    ).run()
    print("[green]sd35_medium: task defaults, default actors, fusion, geometry ok[/green]")  # fmt: skip
