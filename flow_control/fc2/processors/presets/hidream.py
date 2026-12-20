"""HiDream-O1 conventions: no VAE and no text encoder; pixels and token ids go to one transformer.

Latents are pixels scaled by 1/8 (`identity_vae`), packed 32 x 32, so the
geometry is `vae_scale_factor` 1, `patch_size` 32, three channels. The prompt
becomes `input_ids`, and on the edit path also the references' thumbnails
(`pixel_values`, `image_grid_thw`) for the model's own vision tower.
"""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

from pydantic import Field, PositiveInt
from torch import Tensor

from flow_control.fc2.models.arch.hidream.base import HIDREAM_O1_DEV, HIDREAM_O1_FULL
from flow_control.fc2.runtime import ActorName, Row
from flow_control.utils.resize import ResolutionList, resize_to_multiple_of

from ..base import BasePreset, _local, preset_registry
from ..encoders.hidream import HiDreamO1Encoder
from ..vaes.identity import IdentityVAE

HIDREAM_O1_RESOLUTIONS = [
    (2048, 2048),
    (1728, 2304),
    (2304, 1728),
    (1440, 2560),
    (2560, 1440),
    (1664, 2496),
    (2496, 1664),
    (1312, 3104),
    (3104, 1312),
    (1792, 2304),
    (2304, 1792),
]
"""The official `PREDEFINED_RESOLUTIONS`, as (height, width)."""


def _components(repository: str) -> dict[str, dict[str, Any]]:
    """The release's processor files; pixels need no weights."""
    return {
        "encoder": {
            "type": "hidream_o1",
            "loader": {"pretrained_model_id": repository},
        },
        "vae": {"type": "identity_vae"},
    }


@preset_registry.register("hidream_o1_full")
class HiDreamO1FullPreset(BasePreset):
    """HiDream-O1-Image, undistilled: true CFG 5.0 against `" "`. On edits the
    unconditional pass keeps the references (`negative_with_images`)."""

    type: Literal["hidream_o1_full"] = "hidream_o1_full"
    encoder: ActorName[HiDreamO1Encoder] | None = Field(
        default="encoder", validate_default=True
    )
    vae: ActorName[IdentityVAE] = Field(default="vae", validate_default=True)

    vae_scale_factor: PositiveInt = 1
    patch_size: PositiveInt = 32
    latent_channels: PositiveInt = 3
    initial_noise_scale: float = 0.9375
    """The official sampler starts at 7.5 of the model's pixel noise scale 8
    (`--noise_scale_start`)."""

    resize_mode: Literal["list", "multiple_of"] = "list"
    preferred_resolutions: ResolutionList = HIDREAM_O1_RESOLUTIONS
    default_resolution: tuple[int, int] = (2048, 2048)
    multiple_of: PositiveInt = 32
    total_pixels: int = 2048 * 2048

    task_defaults: ClassVar[Mapping[str, Any]] = {
        "encoder_prompt": "",
        "default_negative_prompt": " ",
        "save_negative": True,
        "negative_with_images": True,
    }
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = _components(
        HIDREAM_O1_FULL
    )

    async def encode_prompt(
        self,
        prompt: str,
        images: Sequence[Tensor] = (),
        system_prompt: str | None = None,
    ) -> Row:
        if self.encoder is None:
            raise ValueError(f"{type(self).__name__} needs encoder to encode a prompt")
        return await self.encoder.get().encode(prompt, tuple(images), system_prompt)

    def cost(self, row: Row) -> int:
        return self.tokens(row["image_size"]) + row["input_ids"].shape[1]

    def resize_reference_images(
        self, images: Sequence[Tensor], image_size: tuple[int, int]
    ) -> list[Tensor]:
        """The official count heuristic for the references in the sequence: each
        about the square of a side that shrinks with their number. The
        encoder sizes the thumbnails on its own."""
        # 64ths of the target's longer side, by the number of references.
        shares = ((1, 64), (2, 48), (4, 32), (8, 24))
        share = next((s for most, s in shares if len(images) <= most), 16)
        side = max(image_size) * share // 64
        return [
            resize_to_multiple_of(_local(image), multiple=self.stride, pixels=side**2)
            for image in images
        ]


@preset_registry.register("hidream_o1_dev")
class HiDreamO1DevPreset(HiDreamO1FullPreset):
    """HiDream-O1-Image-Dev, 28-step distilled: guidance-free, no negative."""

    type: Literal["hidream_o1_dev"] = "hidream_o1_dev"
    task_defaults: ClassVar[Mapping[str, Any]] = {
        **HiDreamO1FullPreset.task_defaults,
        "save_negative": False,
    }
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = _components(
        HIDREAM_O1_DEV
    )


if __name__ == "__main__":
    import torch
    from rich import print

    from flow_control.fc2.processors.tasks import t2i, tie
    from flow_control.fc2.runtime import Entry, Runtime, actor_registry

    for tag, negative, repository in (
        ("hidream_o1_full", True, HIDREAM_O1_FULL),
        ("hidream_o1_dev", False, HIDREAM_O1_DEV),
    ):
        task = tie.TIEProcessor.model_validate({"preset": tag})
        assert task.save_negative == negative and task.negative_with_images
        assert task.default_negative_prompt == " " and task.encoder_prompt == ""
        plain = t2i.TextToImageProcessor.model_validate({"preset": tag})
        assert plain.save_negative == negative
        preset = task.preset
        assert preset.stride == 32 and preset.tokens((2048, 2048)) == 4096
        assert preset.noise((64, 96), seed=0).shape == (1, 6, 3072)
        encoder, vae = (
            actor_registry.members()[config["type"]].model_validate(config)
            for config in (preset.default_actors[k] for k in ("encoder", "vae"))
        )
        assert isinstance(encoder, HiDreamO1Encoder) and isinstance(vae, IdentityVAE)
        assert encoder.loader.pretrained_model_id == repository
        assert vae.scaling == 0.125

    class _Check(Entry):
        async def main(self) -> None:
            preset = HiDreamO1DevPreset()
            g = torch.Generator().manual_seed(0)
            large = torch.rand(1, 3, 600, 800, generator=g)
            # One reference keeps about the target's area, two 3/4 of its side
            # each, five 3/8; sides in multiples of 32.
            for count, side in ((1, 1024), (2, 768), (5, 384)):
                sized = preset.resize_reference_images([large] * count, (768, 1024))
                assert len(sized) == count
                h, w = sized[0].shape[2:]
                assert h % 32 == 0 and w % 32 == 0, (h, w)
                assert abs(h * w / side**2 - 1) < 0.05, (count, h, w)
            assert preset.resize_reference_images([], (768, 1024)) == []
            row = await preset.encode_prompt("a red fox")
            assert set(row) == {"input_ids"}
            cost = preset.cost(row | {"image_size": (64, 96)})
            assert cost == 6 + row["input_ids"].shape[1]

    Runtime(
        actors={
            "encoder": HiDreamO1Encoder.model_validate(
                HiDreamO1DevPreset.default_actors["encoder"]
            )
        },
        entry=_Check(),
        device="cpu",
    ).run()
    print(
        "[green]hidream presets: task defaults, actors, reference sizing, cost[/green]"
    )
