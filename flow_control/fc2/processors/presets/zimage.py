"""Z-Image conventions: FLUX.1's VAE and Qwen3 hidden states."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

from pydantic import Field
from torch import Tensor

from flow_control.fc2.runtime import ActorName, Row
from flow_control.utils.resize import ResolutionList

from ..base import BasePreset, preset_registry
from ..encoders.qwen3 import Qwen3Encoder
from ..vaes.flux1 import Flux1VAE


@preset_registry.register("zimage")
class ZImagePreset(BasePreset):
    """Also for Z-Image-Turbo, whose DiT names its repository. The encoder
    reads neither a system prompt nor images."""

    type: Literal["zimage"] = "zimage"
    encoder: ActorName[Qwen3Encoder] | None = Field(
        default="encoder", validate_default=True
    )
    vae: ActorName[Flux1VAE] = Field(default="vae", validate_default=True)

    # https://github.com/Tongyi-MAI/Z-Image says the model supports arbitrary
    # resolutions between 512x512 and 2048x2048.
    resize_mode: Literal["list", "multiple_of"] = "list"
    preferred_resolutions: ResolutionList = [
        # 720p
        (720, 720),
        (896, 512),
        (512, 896),
        (832, 544),
        (544, 832),
        (800, 576),
        (576, 800),
        # 1024p
        (1024, 1024),
        (1152, 896),
        (896, 1152),
        (1152, 864),
        (864, 1152),
        (1248, 832),
        (832, 1248),
        (1280, 720),
        (720, 1280),
        (1344, 576),
        (576, 1344),
        # 1280p
        (1280, 1280),
        (1440, 1120),
        (1120, 1440),
        (1472, 1104),
        (1104, 1472),
        (1536, 1024),
        (1024, 1536),
        (1536, 864),
        (864, 1536),
        (1680, 720),
        (720, 1680),
    ]

    task_defaults: ClassVar[Mapping[str, Any]] = {
        "encoder_prompt": "",
        "default_negative_prompt": "",
        "save_negative": True,
    }
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "encoder": {"type": "qwen3"},
        "vae": {"type": "flux1_vae"},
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


if __name__ == "__main__":
    import torch
    from rich import print

    from flow_control.fc2.processors.tasks import t2i, tie
    from flow_control.fc2.runtime import Entry, Runtime, actor_registry

    for cls in (t2i.TextToImageProcessor, tie.TIEProcessor):
        # Every task takes the defaults it declares; an explicit value wins.
        task = cls.model_validate({"preset": "zimage"})
        assert task.save_negative and task.default_negative_prompt == ""
        assert task.encoder_prompt == "" and task.negative_prompt() == ""
        assert not cls.model_validate({"preset": "zimage", "save_negative": False}).save_negative  # fmt: skip
    # The default components parse as actor declarations.
    actors = {
        name: actor_registry.members()[config["type"]].model_validate(config)
        for name, config in ZImagePreset.default_actors.items()
    }
    assert actors["encoder"].model_dump()["loader"]["pretrained_model_id"] == "Tongyi-MAI/Z-Image"  # fmt: skip
    assert actors["vae"].model_dump()["loader"]["pretrained_model_id"] == "black-forest-labs/FLUX.1-dev"  # fmt: skip

    class _Geometry(Entry):
        async def main(self) -> None:
            # The closest listed aspect ratio: 16:9 is 1280 x 720 at 1024p.
            image = torch.rand(1, 3, 450, 800)
            assert ZImagePreset().resize_image(image).shape[2:] == (720, 1280)

    Runtime(actors={}, entry=_Geometry(), device="cpu").run()
    print("[green]zimage preset: task defaults, default actors, geometry ok[/green]")
