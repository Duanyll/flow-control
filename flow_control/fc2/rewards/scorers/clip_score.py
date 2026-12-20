"""CLIP text-image alignment, and the CLIP network every CLIP-family reward model owns."""

from typing import TYPE_CHECKING, Literal, cast

import torch
import torchvision.transforms as T
from pydantic import PrivateAttr
from torch import Tensor, nn

from flow_control.fc2.models.frozen import FrozenModel
from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import Row, actor_registry
from flow_control.utils.tensor import tensor_to_pil

from ..base import RewardModel
from ..normalize import AffineNormalize, Normalize

if TYPE_CHECKING:
    from transformers import CLIPImageProcessor, CLIPModel, CLIPProcessor

CLIP_L14 = "openai/clip-vit-large-patch14"


def pixel_transform(image_processor: "CLIPImageProcessor") -> T.Compose:
    """The processor's resize, center crop and normalization as tensor ops on
    `[1, C, H, W]` images in `[0, 1]`. Its interpolation and 8-bit rounding
    are not reproduced."""
    config = image_processor.to_dict()
    transforms: list[nn.Module] = []
    if config.get("do_resize"):
        size = config.get("size", {})
        if isinstance(size, int):
            transforms.append(T.Resize(size))
        elif "shortest_edge" in size:
            transforms.append(T.Resize(size["shortest_edge"]))
        elif "height" in size and "width" in size:
            transforms.append(T.Resize((size["height"], size["width"])))
    if config.get("do_center_crop"):
        crop = config.get("crop_size", {})
        if isinstance(crop, int):
            transforms.append(T.CenterCrop(crop))
        elif "height" in crop and "width" in crop:
            transforms.append(T.CenterCrop((crop["height"], crop["width"])))
    if config.get("do_normalize"):
        transforms.append(
            T.Normalize(mean=image_processor.image_mean, std=image_processor.image_std)
        )
    return T.Compose(transforms)


def image_embeddings(clip: "CLIPModel", pixels: Tensor) -> Tensor:
    """L2-normalized projected image features `[B, D]`."""
    embeds = clip.get_image_features(pixel_values=pixels).pooler_output
    return embeds / embeds.norm(p=2, dim=-1, keepdim=True)


class ClipReward(RewardModel, FrozenModel):
    """A CLIP network and the processor that prepares its inputs.

    A batch shares one forward. Tokenization and image preprocessing run in
    `score_batch` on the device thread.
    """

    loader: ModelLoader = ModelLoader(pretrained_model_id=CLIP_L14, dtype="float32")
    processor: ModelLoader | None = None
    """Tokenizer and image processor. None reads them from `loader`'s repository."""

    _processor: "CLIPProcessor | None" = PrivateAttr(default=None)

    @property
    def clip_processor(self) -> "CLIPProcessor":
        if self._processor is None:
            raise RuntimeError(f"{self.name} processor is not loaded")
        return self._processor

    def load(self) -> None:
        from transformers import CLIPProcessor

        source = self.processor or self.loader
        self._processor = source.companion(CLIPProcessor, source.subfolder)
        self.install(self.network())

    def network(self) -> nn.Module:
        """The module to install, built on the host."""
        from transformers import CLIPModel

        return self.loader.build(CLIPModel)

    def close(self) -> None:
        self._processor = None
        super().close()

    def tensor_pixels(self, images: list[Tensor]) -> Tensor:
        """`[B, C, S, S]` network inputs through `pixel_transform`, without leaving the device."""
        transform = pixel_transform(self.clip_processor.image_processor)
        return torch.cat([transform(image) for image in images]).to(self.loader.dtype)

    def pil_pixels(self, images: list[Tensor]) -> Tensor:
        """`[B, C, S, S]` network inputs from 8-bit PIL images through the processor."""
        pictures = [tensor_to_pil(image) for image in images]
        inputs = self.clip_processor(images=pictures, return_tensors="pt")
        return inputs["pixel_values"].to(self.device, self.loader.dtype)


@actor_registry.register("clip_score")
class ClipScoreReward(ClipReward):
    """CLIP logit of the prompt and the image, about 100 times their cosine similarity."""

    type: Literal["clip_score"] = "clip_score"
    normalize: Normalize = AffineNormalize(scale=1 / 30)

    @property
    def fields(self) -> frozenset[str]:
        return frozenset({"clean_image", "prompt"})

    def score_batch(self, rows: list[Row]) -> list[Tensor]:
        text = self.clip_processor(
            text=[row["prompt"] for row in rows],
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        clip = cast("CLIPModel", self.model)
        pixels = self.tensor_pixels([row["clean_image"] for row in rows])
        logits = clip(pixel_values=pixels, **text).logits_per_image  # [B, B]
        return list(logits.diagonal().split(1))


if __name__ == "__main__":
    import asyncio
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from rich import print
    from transformers import CLIPConfig, CLIPModel, CLIPProcessor

    # Take classes from the package path; this file runs as a second copy.
    from flow_control.fc2.rewards.base import ActorScorer, score_all
    from flow_control.fc2.rewards.scorers import (
        aesthetic,
        clip_image_similarity,
        clip_score,
        pickscore,
    )
    from flow_control.fc2.runtime import Entry, Runtime, current

    class _Check(Entry):
        async def main(self) -> None:
            actors = current().actors
            generator = torch.Generator().manual_seed(0)
            sizes = ((64, 96), (80, 80), (120, 40), (50, 70), (224, 224))
            images = [torch.rand(1, 3, *size, generator=generator) for size in sizes]
            prompts = ["a cat", "two dogs on a sofa", "", "noise " * 100, "a b c"]
            rows = [
                Row(
                    clean_image=image,
                    prompt=prompt,
                    reference_images=(image.flip(-1), image),
                    unrelated=torch.zeros(1),
                )
                for image, prompt in zip(images, prompts, strict=True)
            ]
            for name in ("clip_score", "pickscore", "aesthetic", "similarity"):
                actor = actors[name]
                assert isinstance(actor, RewardModel)
                together = torch.stack(
                    await asyncio.gather(*(actor.score(row) for row in rows))
                )
                alone = torch.stack([await actor.score(row) for row in rows])
                assert together.shape == (5, 1) and together.isfinite().all(), together
                # Five rows through micro_batch_size 4 match five single calls.
                torch.testing.assert_close(together, alone, rtol=0, atol=1e-5)
            # The last is the image against itself, through a tuple-valued reference.
            torch.testing.assert_close(alone, torch.ones(5, 1), rtol=0, atol=1e-5)
            # The scorer program takes the actor's default normalization.
            raw, normalized = await score_all(
                [ActorScorer(actor="clip_score"), ActorScorer(actor="pickscore")],
                rows[0],
            )
            expected = (raw[0] / 30, raw[1] / 26)
            torch.testing.assert_close(normalized, expected, rtol=1e-6, atol=0)

    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        path = Path(directory)
        tower = {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
        }
        config = CLIPConfig(
            text_config=tower,
            vision_config=tower | {"image_size": 224, "patch_size": 32},
            projection_dim=768,  # the aesthetic head's input
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            CLIPModel(config).save_pretrained(path / "clip")
            torch.save(aesthetic.AestheticHead().state_dict(), path / "head.pth")
        processor = CLIPProcessor.from_pretrained(CLIP_L14, local_files_only=True)
        processor.save_pretrained(path / "clip")
        loader = ModelLoader(pretrained_model_id=str(path / "clip"), dtype="float32")
        Runtime(
            device="cpu",
            actors={
                "clip_score": clip_score.ClipScoreReward(
                    loader=loader, micro_batch_size=4
                ),
                "pickscore": pickscore.PickScoreReward(
                    loader=loader, processor=loader, micro_batch_size=4
                ),
                "aesthetic": aesthetic.AestheticReward(
                    loader=loader,
                    checkpoint_path=str(path / "head.pth"),
                    micro_batch_size=4,
                ),
                "similarity": clip_image_similarity.ClipImageSimilarityReward(
                    loader=loader, reference="reference[1]", micro_batch_size=4
                ),
            },
            entry=_Check(),
        ).run()
    print(
        "[green]CLIP rewards: batched scores equal single calls, an image matches"
        " itself through a tuple reference, default normalization[/green]"
    )
