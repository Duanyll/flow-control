"""Qwen-Image, Qwen-Image-Edit and Qwen-Image-Layered conventions."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

from pydantic import Field
from torch import Tensor

from flow_control.fc2.runtime import ActorName, Row
from flow_control.utils.resize import ResolutionList

from ..base import BasePreset, preset_registry
from ..encoders.qwen25vl import Qwen25VLEncoder
from ..prompts.templates import register_prompt
from ..vaes.qwen import QwenImageVAE

QWEN_IMAGE_ENCODER = register_prompt(
    "qwen_image_encoder",
    "Describe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:",
)
QWEN_IMAGE_EDIT_ENCODER = register_prompt(
    "qwen_image_edit_encoder",
    "Describe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.",
)

_ENCODER = {
    "type": "qwen25vl",
    "vl_processor": {
        "pretrained_model_id": "Qwen/Qwen-Image-Edit",
        "subfolder": "processor",
    },
}


@preset_registry.register("qwen_image")
class QwenImagePreset(BasePreset):
    type: Literal["qwen_image"] = "qwen_image"
    encoder: ActorName[Qwen25VLEncoder] | None = Field(
        default="encoder", validate_default=True
    )
    vae: ActorName[QwenImageVAE] = Field(default="vae", validate_default=True)

    default_resolution: tuple[int, int] = (1328, 1328)
    resize_mode: Literal["list", "multiple_of"] = "list"
    preferred_resolutions: ResolutionList = [
        (1328, 1328),
        (1664, 928),
        (928, 1664),
        (1472, 1104),
        (1104, 1472),
        (1584, 1056),
        (1056, 1584),
    ]
    total_pixels: int = 1328 * 1328

    task_defaults: ClassVar[Mapping[str, Any]] = {
        "encoder_prompt": QWEN_IMAGE_ENCODER,
        "save_negative": True,
    }
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "encoder": _ENCODER,
        "vae": {"type": "qwen_vae"},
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


@preset_registry.register("qwen_image_edit")
class QwenImageEditPreset(QwenImagePreset):
    """Also for Edit-2509 and later, whose DiT names its repository."""

    type: Literal["qwen_image_edit"] = "qwen_image_edit"
    task_defaults: ClassVar[Mapping[str, Any]] = {
        "encoder_prompt": QWEN_IMAGE_EDIT_ENCODER,
        "save_negative": True,
        "max_reference_images": 3,
        # The official pipelines encode the negative prompt with the references.
        "negative_with_images": True,
    }
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "encoder": _ENCODER | {"tokenizer_max_length": 0},
        "vae": {"type": "qwen_vae"},
    }


@preset_registry.register("qwen_image_layered")
class QwenImageLayeredPreset(QwenImagePreset):
    """The Layered VAE encodes and decodes RGBA."""

    type: Literal["qwen_image_layered"] = "qwen_image_layered"
    default_resolution: tuple[int, int] = (640, 640)
    resize_mode: Literal["list", "multiple_of"] = "multiple_of"
    total_pixels: int = 640 * 640
    task_defaults: ClassVar[Mapping[str, Any]] = {
        "encoder_prompt": QWEN_IMAGE_ENCODER,
        "save_negative": True,
        "default_num_layers": 4,
    }
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "encoder": _ENCODER,
        "vae": {
            "type": "qwen_vae",
            "loader": {
                "pretrained_model_id": "Qwen/Qwen-Image-Layered",
                "subfolder": "vae",
            },
        },
    }


if __name__ == "__main__":
    import torch
    from rich import print

    from flow_control.fc2.processors.base import task_registry
    from flow_control.fc2.processors.prompts.templates import parse_prompt
    from flow_control.fc2.processors.tasks import qwen_layered, t2i, tie
    from flow_control.fc2.runtime import Entry, Runtime, actor_registry

    assert parse_prompt("@qwen_image_edit_encoder") == QWEN_IMAGE_EDIT_ENCODER
    expected = {
        "qwen_image": {"encoder_prompt": QWEN_IMAGE_ENCODER, "save_negative": True},
        "qwen_image_edit": {
            "encoder_prompt": QWEN_IMAGE_EDIT_ENCODER,
            "max_reference_images": 3,
            "negative_with_images": True,
        },
        "qwen_image_layered": {"default_num_layers": 4},
    }
    tasks = {"t2i": t2i, "tie": tie, "qwen_layered": qwen_layered}
    for tag, values in expected.items():
        # Every task takes the defaults it declares; an explicit value wins.
        for name in tasks:
            task = task_registry.members()[name].model_validate({"preset": tag})
            for key, value in values.items():
                assert getattr(task, key, value) == value, (tag, name, key)
            assert task.save_negative
            explicit = {"preset": tag, "save_negative": False}
            assert (
                not task_registry.members()[name].model_validate(explicit).save_negative
            )
        # The default components parse as actor declarations.
        preset = preset_registry.members()[tag]()
        actors = {
            name: actor_registry.members()[config["type"]].model_validate(config)
            for name, config in preset.default_actors.items()
        }
        assert (
            actors["encoder"].model_dump()["vl_processor"]["subfolder"] == "processor"
        )
        layered = tag == "qwen_image_layered"
        repository = "Qwen/Qwen-Image-Layered" if layered else "Qwen/Qwen-Image"
        assert actors["vae"].model_dump()["loader"]["pretrained_model_id"] == repository
    edit = QwenImageEditPreset().default_actors["encoder"]
    assert edit["tokenizer_max_length"] == 0 and "tokenizer_max_length" not in _ENCODER

    class _Geometry(Entry):
        async def main(self) -> None:
            # Qwen-Image fits the closest listed aspect ratio; Layered keeps
            # the image's at about 640 x 640 pixels.
            image = torch.rand(1, 3, 450, 800)
            assert QwenImagePreset().resize_image(image).shape[2:] == (928, 1664)
            size = QwenImageLayeredPreset().resize_image(image).shape[2:]
            assert size[0] % 32 == 0 and size[1] % 32 == 0 and size[1] > 1.6 * size[0]
            assert abs(size[0] * size[1] / 640**2 - 1) < 0.1, size

    Runtime(actors={}, entry=_Geometry(), device="cpu").run()
    print("[green]qwen presets: task defaults, default actors, geometry ok[/green]")
