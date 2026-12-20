"""LAION's improved aesthetic predictor: a regression head on CLIP ViT-L/14 image features.

https://github.com/christophschuhmann/improved-aesthetic-predictor. Raw scores
lie in about `[3, 8]`; `AffineNormalize(scale=0.1)` on the scorer maps them to
about `[0, 1]`.
"""

from typing import TYPE_CHECKING, Literal

import torch
from huggingface_hub import hf_hub_download
from torch import Tensor, nn

from flow_control.fc2.runtime import Row, actor_registry
from flow_control.utils.logging import get_logger

from .clip_score import ClipReward, image_embeddings

if TYPE_CHECKING:
    from transformers import CLIPModel

logger = get_logger(__name__)


class AestheticHead(nn.Module):
    """The layout of `sac+logos+ava1-l14-linearMSE.pth`: five linear layers
    with dropout between the first four and, as trained, no activations."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(768, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    def forward(self, embeds: Tensor) -> Tensor:
        return self.layers(embeds)


class AestheticPredictor(nn.Module):
    def __init__(self, clip: "CLIPModel", head: AestheticHead) -> None:
        super().__init__()
        self.clip = clip
        self.head = head

    def forward(self, pixels: Tensor) -> Tensor:
        """`[B, 1]` scores of the network inputs of B images."""
        return self.head(image_embeddings(self.clip, pixels))


@actor_registry.register("aesthetic")
class AestheticReward(ClipReward):
    type: Literal["aesthetic"] = "aesthetic"
    checkpoint_path: str | None = None
    """The head's `.pth` file. None reads it from the Hugging Face repository
    `camenduru/improved-aesthetic-predictor`."""

    def network(self) -> nn.Module:
        from transformers import CLIPModel

        path = self.checkpoint_path or hf_hub_download(
            repo_id="camenduru/improved-aesthetic-predictor",
            filename="sac+logos+ava1-l14-linearMSE.pth",
        )
        head = AestheticHead()
        head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        logger.info(f"Loaded the aesthetic head from {path}")
        return AestheticPredictor(self.loader.build(CLIPModel), head)

    def score_batch(self, rows: list[Row]) -> list[Tensor]:
        pixels = self.pil_pixels([row["clean_image"] for row in rows])
        return list(self.model(pixels))
