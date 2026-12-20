"""HiDream-O1's prompt ids, and on the edit path its references' SigLIP thumbnails."""

import asyncio
from typing import TYPE_CHECKING, Any, Literal

from pydantic import PrivateAttr
from torch import Tensor

from flow_control.fc2.models.arch.hidream.base import HIDREAM_O1_FULL
from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import Row, actor_registry, host
from flow_control.utils.resize import resize_to_resolution
from flow_control.utils.tensor import remove_alpha_channel

from .base import Encoder

if TYPE_CHECKING:
    from transformers import Qwen3VLProcessor


@actor_registry.register("hidream_o1")
class HiDreamO1Encoder(Encoder):
    """A tokenizer and image processor; the transformer that denoises reads the ids.

    `input_ids` `[1, L]` are the text of the official `build_t2i_text_sample`:
    the chat template, `boi_token`, then `num_timestep_tokens` timestep tokens.
    The image tokens depend on the resolution, and the DiT appends them. With
    images, the user turn opens with one placeholder per image, expanded to
    its thumbnail's tokens, and the row adds the thumbnails' `pixel_values`
    and `image_grid_thw` for the model's own vision tower. Host tensors.
    """

    type: Literal["hidream_o1"] = "hidream_o1"
    loader: ModelLoader = ModelLoader(pretrained_model_id=HIDREAM_O1_FULL)
    """The release's processor files: tokenizer, chat template, image processor."""
    boi_token: str = "<|boi_token|>"
    tms_token: str = "<|tms_token|>"
    num_timestep_tokens: int = 1
    condition_image_size: int = 384
    """Thumbnail side for up to four images (official `CONDITION_IMAGE_SIZE`);
    five to eight get three quarters of it, more get half."""

    _processor: "Qwen3VLProcessor | None" = PrivateAttr(default=None)
    # The text-only and the image path call the tokenizer with different
    # padding, which it keeps from one call to the next.
    _tokenizing: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)

    @property
    def processor(self) -> "Qwen3VLProcessor":
        if self._processor is None:
            raise RuntimeError(f"{self.name} processor is not loaded")
        return self._processor

    def load(self) -> None:
        from transformers import Qwen3VLProcessor

        self._processor = self.loader.companion(Qwen3VLProcessor, self.loader.subfolder)

    def close(self) -> None:
        self._processor = None

    async def conditions(
        self, prompt: str, images: tuple[Tensor, ...], system_prompt: str | None
    ) -> Row:
        # Resized where the images are; only the thumbnails come to the host.
        side = self.thumbnail_size(len(images))
        thumbnails = [await host(self.thumbnail(image, side)) for image in images]
        async with self._tokenizing:
            return await asyncio.to_thread(
                self.tokenize, prompt, thumbnails, system_prompt
            )

    def thumbnail_size(self, count: int) -> int:
        if count <= 4:
            return self.condition_image_size
        if count <= 8:
            return self.condition_image_size * 48 // 64
        return self.condition_image_size // 2

    def thumbnail(self, image: Tensor, side: int) -> Tensor:
        """About `side` squared pixels in multiples of 32, at the image's aspect."""
        from flow_control.third_party.hidream_o1 import calculate_dimensions

        image = remove_alpha_channel(image)
        width, height = calculate_dimensions(side, image.shape[3] / image.shape[2])
        return resize_to_resolution(image, (height, width))

    # ----------------------------- Worker thread ----------------------------- #

    def template(self, content: Any, system_prompt: str | None) -> str:
        processor: Any = self.processor
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return text + self.boi_token + self.tms_token * self.num_timestep_tokens

    def tokenize(
        self, prompt: str, thumbnails: list[Tensor], system_prompt: str | None
    ) -> Row:
        processor: Any = self.processor
        if not thumbnails:
            text = self.template(prompt, system_prompt)
            ids = processor.tokenizer.encode(
                text, return_tensors="pt", add_special_tokens=False
            )
            return Row(input_ids=ids)
        content: list[dict[str, Any]] = [{"type": "image"} for _ in thumbnails]
        content.append({"type": "text", "text": prompt})
        inputs = processor(
            text=[self.template(content, system_prompt)],
            images=thumbnails,
            text_kwargs={"padding": "longest", "return_tensors": "pt"},
            # The images are in [0, 1] already.
            images_kwargs={"do_rescale": False, "return_tensors": "pt"},
        )
        return Row(
            input_ids=inputs.input_ids,
            pixel_values=inputs.pixel_values,
            image_grid_thw=inputs.image_grid_thw,
        )


if __name__ == "__main__":
    import torch
    from rich import print

    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    class _Check(Entry):
        encoder: ActorName[HiDreamO1Encoder] = Binding("encoder", HiDreamO1Encoder)

        async def main(self) -> None:
            encoder = self.encoder.get()
            tokenizer: Any = encoder.processor.tokenizer
            text = (await encoder.encode("a red fox"))["input_ids"]
            decoded = tokenizer.decode(text[0])
            assert decoded.startswith("<|im_start|>user\na red fox<|im_end|>"), decoded
            assert decoded.endswith("assistant\n<|boi_token|><|tms_token|>"), decoded
            system = await encoder.encode("a red fox", system_prompt="Be literal.")
            assert tokenizer.decode(system["input_ids"][0]).startswith(
                "<|im_start|>system\nBe literal.<|im_end|>"
            )
            g = torch.Generator().manual_seed(0)
            images = (torch.rand(1, 3, 300, 500, generator=g),) * 2 + (
                torch.rand(1, 4, 640, 480, generator=g),
            )
            rows = await asyncio.gather(
                encoder.encode("swap them", images[:1]),
                encoder.encode("swap them", images),
                encoder.encode("a red fox"),
            )
            assert torch.equal(rows[2]["input_ids"], text)
            for row, count in zip(rows[:2], (1, 3), strict=True):
                grids = row["image_grid_thw"]
                assert grids.shape == (count, 3) and grids.dtype == torch.long
                # One placeholder token per merged 2 x 2 patch of each thumbnail.
                image_token = tokenizer.convert_tokens_to_ids("<|image_pad|>")
                placeholders = int((row["input_ids"] == image_token).sum())
                assert placeholders == int(grids.prod(dim=1).sum()) // 4
                assert row["pixel_values"].shape[0] == int(grids.prod(dim=1).sum())
            # 384-pixel thumbnails in multiples of 32: 288 x 480 for 3:5.
            assert rows[0]["image_grid_thw"].tolist() == [[1, 18, 30]]

    Runtime(actors={"encoder": HiDreamO1Encoder()}, entry=_Check(), device="cpu").run()
    print("[green]hidream_o1: chat template, timestep token, thumbnails[/green]")
