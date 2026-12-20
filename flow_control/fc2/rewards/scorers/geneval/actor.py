"""GenEval as a reward model: Mask2Former finds the objects, CLIP names their colors."""

from collections.abc import Sequence
from functools import partial
from typing import Any, Literal

import torch
import torch.nn.functional as F
from PIL import Image
from pydantic import PrivateAttr
from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry
from flow_control.third_party import clip_benchmark_zeroshot as zsc
from flow_control.third_party.mask2former import (
    COCO_THING_CLASSES,
    load_mask2former_swin_s,
)
from flow_control.utils.tensor import tensor_to_pil

from ...base import RewardModel
from .evaluate import COLORS, Detection, GenevalRules


@actor_registry.register("geneval")
class GenevalReward(GenevalRules, RewardModel):
    """GenEval's soft score in `[0, 1]` of `clean_image` against the row's
    `tag`, `include` and `exclude` (see `GenevalRules`). Rows are scored one
    after another."""

    type: Literal["geneval"] = "geneval"
    checkpoint_path: str
    """mmdetection's Mask2Former Swin-S COCO instance checkpoint: https://download.openmmlab.com/mmdetection/v3.0/mask2former/mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco/mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco_20220504_001756-c9d0c4f2.pth"""
    clip_arch: str = "ViT-L-14"
    clip_pretrained: str = "openai"
    """open_clip weights of the zero-shot color classifier."""

    _detector: Any = PrivateAttr(default=None)
    _clip: Any = PrivateAttr(default=None)
    _transform: Any = PrivateAttr(default=None)
    _tokenizer: Any = PrivateAttr(default=None)
    _classifiers: dict[str, Tensor] = PrivateAttr(default_factory=dict)
    """Color weights per class name, built on first use while awake."""

    @property
    def fields(self) -> frozenset[str]:
        return frozenset({"clean_image", "tag", "include", "exclude"})

    def load(self) -> None:
        import open_clip

        self._detector = load_mask2former_swin_s(self.checkpoint_path, device="cpu")
        self._clip, _, self._transform = open_clip.create_model_and_transforms(
            self.clip_arch, pretrained=self.clip_pretrained
        )
        self._clip.eval()
        self._tokenizer = open_clip.get_tokenizer(self.clip_arch)

    def wake(self, use: str) -> None:
        self._detector.to(self.device)
        self._clip.to(self.device)

    def sleep(self) -> None:
        self._detector.to("cpu")
        self._clip.to("cpu")
        self._classifiers.clear()

    def close(self) -> None:
        self._detector = self._clip = self._transform = self._tokenizer = None
        self._classifiers.clear()

    def score_batch(self, rows: list[Row]) -> list[Tensor]:
        return [self.score_one(row) for row in rows]

    def score_one(self, row: Row) -> Tensor:
        image = row["clean_image"]
        (result,) = self._detector(image)
        detected = self.detect(
            result.scores.cpu().numpy(),
            result.labels.cpu().numpy(),
            result.bboxes.cpu().numpy(),
            result.masks.cpu().numpy(),
            COCO_THING_CLASSES,
            row.get("tag"),
        )
        picture = tensor_to_pil(image)
        _, score = self.evaluate(row, detected, partial(self.colors, picture))
        return torch.tensor([score], device=self.device)

    def colors(
        self, picture: Image.Image, objects: Sequence[Detection], classname: str
    ) -> list[str]:
        """Each object masked onto gray and cut to its box, then CLIP's pick
        among `COLORS` for "a photo of a {color} {classname}"."""
        if classname not in self._classifiers:
            templates = [
                f"a photo of a {{c}} {classname}",
                f"a photo of a {{c}}-colored {classname}",
                "a photo of a {c} object",
            ]
            self._classifiers[classname] = zsc.zero_shot_classifier(
                self._clip, self._tokenizer, COLORS, templates, str(self.device)
            )
        gray = Image.new("RGB", picture.size, color="#999")
        crops = [
            Image.composite(picture, gray, Image.fromarray(obj.mask)).crop(
                obj.box[:4].astype(int).tolist()
            )
            for obj in objects
        ]
        pixels = torch.stack([self._transform(crop) for crop in crops])
        with torch.autocast(self.device.type):
            features = F.normalize(
                self._clip.encode_image(pixels.to(self.device)), dim=-1
            )
            logits = 100.0 * features @ self._classifiers[classname]
        return [COLORS[index] for index in logits.float().argmax(1).tolist()]


if __name__ == "__main__":
    import sys

    from rich import print

    from flow_control.fc2.runtime import Entry, Runtime, current
    from flow_control.utils.tensor import pil_to_tensor

    # A COCO photo of two cats and two remotes on a couch, as FC1's example:
    # http://images.cocodataset.org/val2017/000000039769.jpg
    checkpoint, path = sys.argv[1:3]
    image = pil_to_tensor(Image.open(path).convert("RGB"))
    cases = {
        "2 cats": Row(tag="single_object", include=[{"class": "cat", "count": 2}]),
        "1 dog": Row(tag="single_object", include=[{"class": "dog", "count": 1}]),
        "2 remotes, no cat": Row(
            tag="single_object",
            include=[{"class": "tv remote", "count": 2}],
            exclude=[{"class": "cat", "count": 1}],
        ),
    }
    modes = ("reward_server", "original")

    class _Demo(Entry):
        async def main(self) -> None:
            for mode in modes:
                reward = current().actors[mode]
                assert isinstance(reward, GenevalReward)
                print(f"[bold]{mode}[/bold]")
                for name, metadata in cases.items():
                    value = await reward.score(metadata | {"clean_image": image})
                    print(f"  {name:<20s} {float(value):.4f}")

    Runtime(
        actors={
            mode: GenevalReward(checkpoint_path=checkpoint, scoring_mode=mode)
            for mode in modes
        },
        entry=_Demo(),
    ).run()
