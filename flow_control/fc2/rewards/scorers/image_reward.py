"""ImageReward (THUDM): a regression head on BLIP's image-grounded text features.

https://github.com/THUDM/ImageReward, vendored in `flow_control.third_party.imagereward`.
Raw scores are standardized by the training statistics, about `[-2, 2]`; a
`sigmoid` normalize on the scorer bounds them.
"""

from typing import TYPE_CHECKING, Literal

import torch
from huggingface_hub import hf_hub_download
from pydantic import PrivateAttr
from torch import Tensor

from flow_control.fc2.runtime import Row, actor_registry
from flow_control.utils.logging import get_logger
from flow_control.utils.tensor import tensor_to_pil

from ..base import RewardModel

if TYPE_CHECKING:
    from flow_control.third_party.imagereward import ImageReward

logger = get_logger(__name__)

REPOSITORY = "THUDM/ImageReward"


@actor_registry.register("image_reward")
class ImageRewardReward(RewardModel):
    """The ImageReward score of the prompt and the image. Images go through
    8-bit PIL and the model's own preprocessing; a batch shares one forward."""

    type: Literal["image_reward"] = "image_reward"
    checkpoint_path: str | None = None
    """`ImageReward.pt`. None reads it from the Hugging Face repository `THUDM/ImageReward`."""
    med_config_path: str | None = None
    """The BLIP text encoder's `med_config.json`. None reads it from the same repository."""

    _model: "ImageReward | None" = PrivateAttr(default=None)

    @property
    def fields(self) -> frozenset[str]:
        return frozenset({"clean_image", "prompt"})

    @property
    def model(self) -> "ImageReward":
        if self._model is None:
            raise RuntimeError(f"{self.name} is not loaded")
        return self._model

    def load(self) -> None:
        from flow_control.third_party.imagereward import ImageReward

        med_config = self.med_config_path or hf_hub_download(
            repo_id=REPOSITORY, filename="med_config.json"
        )
        path = self.checkpoint_path or hf_hub_download(
            repo_id=REPOSITORY, filename="ImageReward.pt"
        )
        logger.info(f"Loading ImageReward from {path} with {med_config}")
        model = ImageReward(med_config=med_config)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self._model = model.eval().requires_grad_(False)

    def wake(self, use: str) -> None:
        self.model.to(self.device)

    def sleep(self) -> None:
        self.model.to("cpu")

    def close(self) -> None:
        self._model = None

    def score_batch(self, rows: list[Row]) -> list[Tensor]:
        model = self.model
        text = model.blip.tokenizer(
            [row["prompt"] for row in rows],
            padding="max_length",
            truncation=True,
            max_length=35,
            return_tensors="pt",
        ).to(self.device)
        pictures = [tensor_to_pil(row["clean_image"]) for row in rows]
        pixels = torch.stack([model.preprocess(picture) for picture in pictures])
        images = model.blip.visual_encoder(pixels.to(self.device))
        features = model.blip.text_encoder(
            text.input_ids,
            attention_mask=text.attention_mask,
            encoder_hidden_states=images,
            encoder_attention_mask=torch.ones(
                images.shape[:-1], dtype=torch.long, device=self.device
            ),
            return_dict=True,
        ).last_hidden_state[:, 0]
        rewards = (model.mlp(features.float()) - model.mean) / model.std  # [B, 1]
        return list(rewards)


if __name__ == "__main__":
    import asyncio

    from PIL import Image
    from rich import print

    # Take classes from the package path; this file runs as a second copy.
    from flow_control.fc2.rewards.scorers import image_reward
    from flow_control.fc2.runtime import Entry, Runtime, current
    from flow_control.utils.tensor import pil_to_tensor

    # Real weights: run as a short Slurm job.
    image = pil_to_tensor(Image.open("examples/assets/image1.png").convert("RGB"))
    dinner = "Roast dinner with potatoes, brussels sprouts and carrots, red wine"
    prompts = (dinner, "A picture of a sports car on a race track", "a photo")

    class _Check(Entry):
        async def main(self) -> None:
            actor = current().actors["image_reward"]
            assert isinstance(actor, RewardModel)
            rows = [Row(clean_image=image, prompt=prompt) for prompt in prompts]
            alone = torch.stack([await actor.score(row) for row in rows])
            together = torch.stack(
                await asyncio.gather(*(actor.score(row) for row in rows))
            )
            assert alone.shape == (3, 1), alone.shape
            torch.testing.assert_close(together, alone, rtol=0, atol=1e-4)
            print(f"ImageReward: dinner, car, a photo {alone.flatten().tolist()}")
            assert alone[0] > alone[1], alone
            # FC1's regression anchor, from before any transformers 5.x shim.
            assert abs(alone[2].item() + 0.57376) < 1e-3, alone[2]

    actor = image_reward.ImageRewardReward()
    Runtime(actors={"image_reward": actor}, entry=_Check()).run()
    print(
        "[green]ImageReward: ordering, FC1's anchor, batched equals single calls[/green]"
    )
