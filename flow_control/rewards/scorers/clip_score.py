from typing import Any, Literal

import torch
import torchvision.transforms as T
from pydantic import ConfigDict, Field, PrivateAttr
from torch import Tensor

from flow_control.samplers.node import Row
from flow_control.utils.weight_cache import pretrained_dir

from ..base import BaseScorer, LocalReward, scorer_registry
from ..normalize import AffineNormalize, Normalize


@scorer_registry.register("clip_score")
class ClipScoreScorer(BaseScorer, LocalReward[Row, Tensor]):
    """CLIP-based text-image alignment reward."""

    type: Literal["clip_score"] = "clip_score"
    model_name: str = "openai/clip-vit-large-patch14"
    normalize: Normalize = Field(
        default_factory=lambda: AffineNormalize(scale=1.0 / 30.0)
    )

    model_config = ConfigDict(extra="forbid")

    _model: Any = PrivateAttr(default=None)
    _processor: Any = PrivateAttr(default=None)
    _transform: Any = PrivateAttr(default=None)
    _device: Any = PrivateAttr(default=None)

    @property
    def fields(self) -> set[str]:
        return {"clean_image", "prompt"}

    def load(self, device: torch.device) -> None:
        from transformers import CLIPModel, CLIPProcessor

        self._device = device
        source = pretrained_dir(self.model_name) or self.model_name
        model = CLIPModel.from_pretrained(source)
        model.eval()
        # transformers wraps `to()` in functools.wraps, so both checkers read the
        # decorated signature as unbound and take `device` for `self`.
        self._model = model.to(device)  # ty: ignore[invalid-argument-type]
        self._processor = CLIPProcessor.from_pretrained(source)

        # Build image transform from processor config
        img_proc = self._processor.image_processor
        config = img_proc.to_dict()
        transforms: list[torch.nn.Module] = []

        if config.get("do_resize"):
            size = config.get("size", {})
            if isinstance(size, int):
                transforms.append(T.Resize(size))
            elif "shortest_edge" in size:
                transforms.append(T.Resize(size["shortest_edge"]))
            elif "height" in size and "width" in size:
                transforms.append(T.Resize((size["height"], size["width"])))

        if config.get("do_center_crop"):
            crop_size = config.get("crop_size", {})
            if isinstance(crop_size, int):
                transforms.append(T.CenterCrop(crop_size))
            elif "height" in crop_size and "width" in crop_size:
                transforms.append(
                    T.CenterCrop((crop_size["height"], crop_size["width"]))
                )

        if config.get("do_normalize"):
            transforms.append(
                T.Normalize(mean=img_proc.image_mean, std=img_proc.image_std)
            )

        self._transform = T.Compose(transforms)

    @torch.no_grad()
    def run_batch(self, rows: list[Row]) -> list[Tensor]:
        return [self._score_row(row) for row in rows]

    def _score_row(self, row: Row) -> Tensor:
        """Compute CLIP score for a single sample.

        Expects ``row["clean_image"]`` ([1, C, H, W] in [0, 1]) and
        ``row["prompt"]`` (str).
        """
        image = row["clean_image"]  # [1, C, H, W]
        prompt = row["prompt"]

        pixels = self._transform(image).to(device=self._device, dtype=self._model.dtype)
        text_inputs = self._processor(
            text=[prompt] if isinstance(prompt, str) else prompt,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        text_inputs = {k: v.to(device=self._device) for k, v in text_inputs.items()}
        outputs = self._model(pixel_values=pixels, **text_inputs)
        # Raw CLIP logits ``[1]``; the configured normalize is applied later.
        return outputs.logits_per_image.diagonal()
