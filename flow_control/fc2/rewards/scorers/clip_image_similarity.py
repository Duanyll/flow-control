"""CLIP image-to-image cosine similarity against a condition image."""

from typing import TYPE_CHECKING, Literal, cast

from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry
from flow_control.utils.condition_image import ConditionImage, ConditionImageSpec

from .clip_score import ClipReward, image_embeddings

if TYPE_CHECKING:
    from transformers import CLIPModel


@actor_registry.register("clip_image_similarity")
class ClipImageSimilarityReward(ClipReward):
    """Cosine similarity of the CLIP embeddings of `clean_image` and `reference`,
    in `[-1, 1]` and usually in `[0, 1]` for natural images. Configure the
    scorer's `normalize` to remap it."""

    type: Literal["clip_image_similarity"] = "clip_image_similarity"
    reference: ConditionImageSpec = "reference"
    """Condition image to compare against, such as `"reference[1]"` or `"control"`."""

    @property
    def fields(self) -> frozenset[str]:
        return frozenset(
            {"clean_image", ConditionImage.parse(self.reference).image_field}
        )

    def score_batch(self, rows: list[Row]) -> list[Tensor]:
        reference = ConditionImage.parse(self.reference)
        images = [row["clean_image"] for row in rows]
        images += [reference.image(row) for row in rows]
        embeds = image_embeddings(
            cast("CLIPModel", self.model), self.tensor_pixels(images)
        )
        clean, references = embeds.chunk(2)
        return list((clean * references).sum(dim=-1).split(1))
