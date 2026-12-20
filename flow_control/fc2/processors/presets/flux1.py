"""FLUX.1 conventions shared by all tasks that use these weights."""

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

from pydantic import Field
from torch import Tensor

from flow_control.fc2.runtime import ActorName, Row
from flow_control.utils.resize import ResolutionList

from ..base import BasePreset, preset_registry
from ..encoders.clip_t5 import CLIPTextEncoder, T5TextEncoder
from ..vaes.flux1 import Flux1VAE

_WIDE = [
    (672, 1568),
    (688, 1504),
    (720, 1456),
    (752, 1392),
    (800, 1328),
    (832, 1248),
    (880, 1184),
    (944, 1104),
]
FLUX1_RESOLUTIONS = [*_WIDE, (1024, 1024), *((w, h) for h, w in reversed(_WIDE))]


@preset_registry.register("flux1")
class Flux1Preset(BasePreset):
    type: Literal["flux1"] = "flux1"
    t5: ActorName[T5TextEncoder] | None = Field(default="t5", validate_default=True)
    clip: ActorName[CLIPTextEncoder] | None = Field(
        default="clip", validate_default=True
    )
    vae: ActorName[Flux1VAE] = Field(default="vae", validate_default=True)

    resize_mode: Literal["list", "multiple_of"] = "list"
    preferred_resolutions: ResolutionList = FLUX1_RESOLUTIONS
    total_pixels: int = 1024 * 1024
    task_defaults: ClassVar[Mapping[str, Any]] = {"max_reference_images": 4}
    default_actors: ClassVar[Mapping[str, Mapping[str, Any]]] = {
        "t5": {"type": "t5"},
        "clip": {"type": "clip"},
        "vae": {"type": "flux1_vae"},
    }

    async def encode_prompt(
        self,
        prompt: str,
        images: Sequence[Tensor] = (),
        system_prompt: str | None = None,
    ) -> Row:
        if self.t5 is None or self.clip is None:
            raise ValueError("FLUX.1 needs both t5 and clip to encode a raw prompt")
        async with asyncio.TaskGroup() as tasks:
            text = tasks.create_task(self.t5.get().encode(prompt))
            pooled = tasks.create_task(self.clip.get().encode(prompt))
        return text.result() | pooled.result()
