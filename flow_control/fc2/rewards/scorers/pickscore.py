"""PickScore: a CLIP-H fine-tuned on human preferences between generated images."""

from typing import TYPE_CHECKING, Literal, cast

from torch import Tensor

from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import Row, actor_registry

from ..normalize import AffineNormalize, Normalize
from .clip_score import ClipReward, image_embeddings

if TYPE_CHECKING:
    from transformers import CLIPModel


@actor_registry.register("pickscore")
class PickScoreReward(ClipReward):
    """The PickScore logit of the prompt and the image, about 20 for a good match."""

    type: Literal["pickscore"] = "pickscore"
    normalize: Normalize = AffineNormalize(scale=1 / 26)
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="yuvalkirstain/PickScore_v1", dtype="float32"
    )
    processor: ModelLoader | None = ModelLoader(
        pretrained_model_id="laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
    )

    @property
    def fields(self) -> frozenset[str]:
        return frozenset({"clean_image", "prompt"})

    def score_batch(self, rows: list[Row]) -> list[Tensor]:
        clip = cast("CLIPModel", self.model)
        images = image_embeddings(
            clip, self.pil_pixels([row["clean_image"] for row in rows])
        )
        tokens = self.clip_processor(
            text=[row["prompt"] for row in rows],
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(self.device)
        texts = clip.get_text_features(**tokens).pooler_output
        texts = texts / texts.norm(p=2, dim=-1, keepdim=True)
        scores = clip.logit_scale.exp() * (texts * images).sum(dim=-1)
        return list(scores.split(1))
