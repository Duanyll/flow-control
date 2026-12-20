"""Decompose an image into a base image and RGBA layers (Qwen-Image-Layered)."""

import asyncio
from typing import ClassVar, Literal

import torch
from pydantic import NonNegativeInt
from torch import Tensor

from flow_control.fc2.runtime import Row
from flow_control.utils.merge_images import merge_images

from ..base import BaseProcessor, require, task_registry
from ..prompts.templates import PromptStr, register_prompt

QWEN_LAYERED_CAPTION_CN = register_prompt(
    "qwen_layered_caption_cn",
    """
# 图像标注器
你是一个专业的图像标注器。请基于输入图像，撰写图注:
1. 使用自然、描述性的语言撰写图注，不要使用结构化形式或富文本形式。
2. 通过加入以下内容，丰富图注细节：
 - 对象的属性：如数量、颜色、形状、大小、位置、材质、状态、动作等
 - 对象间的视觉关系：如空间关系、功能关系、动作关系、从属关系、比较关系、因果关系等
 - 环境细节：例如天气、光照、颜色、纹理、气氛等
 - 文字内容：识别图像中清晰可见的文字，不做翻译和解释，用引号在图注中强调
3. 保持真实性与准确性：
 - 不要使用笼统的描述
 - 描述图像中所有可见的信息，但不要加入没有在图像中出现的内容
""",
)
QWEN_LAYERED_CAPTION_EN = register_prompt(
    "qwen_layered_caption_en",
    """
# Image Annotator
You are a professional image annotator. Please write an image caption based on the input image:
1. Write the caption using natural, descriptive language without structured formats or rich text.
2. Enrich caption details by including: 
 - Object attributes, such as quantity, color, shape, size, material, state, position, actions, and so on
 - Vision Relations between objects, such as spatial relations, functional relations, possessive relations, attachment relations, action relations, comparative relations, causal relations, and so on
 - Environmental details, such as weather, lighting, colors, textures, atmosphere, and so on
 - Identify the text clearly visible in the image, without translation or explanation, and highlight it in the caption with quotation marks
3. Maintain authenticity and accuracy:
 - Avoid generalizations
 - Describe all visible information in the image, while do not add information not explicitly shown in the image
""",
)


@task_registry.register("qwen_layered")
class QwenImageLayeredProcessor(BaseProcessor):
    """`image_latents` encode the source image with `condition_posterior`. The
    generated sequence holds `num_layers + 1` frames of the source's size, one
    after another: the whole image, then each layer. A training row brings
    its layers; `clean_latents` encode the source and the layers, fit to the
    source, with `target_posterior`."""

    task: Literal["qwen_layered"] = "qwen_layered"
    default_num_layers: NonNegativeInt = 4
    """Layers of a request that names no `num_layers`."""
    caption_prompt: PromptStr = QWEN_LAYERED_CAPTION_EN
    """What `llm` is asked about an image that comes without a prompt."""
    posterior_fields: ClassVar[tuple[str, ...]] = ("clean_latents", "image_latents")

    async def prepare_training_row(self, row: Row) -> Row:
        require(row, "clean_image", "layer_images")
        preset = self.preset
        image = preset.resize_image(row["clean_image"])
        size = (image.shape[2], image.shape[3])
        layers = [preset.resize_to(layer, size) for layer in row["layer_images"]]
        prompt = await self.caption(row, image, self.caption_prompt)
        async with asyncio.TaskGroup() as tasks:
            source = tasks.create_task(
                preset.encode_latents(image, preset.condition_posterior)
            )
            frames = [
                tasks.create_task(preset.encode_latents(x, preset.target_posterior))
                for x in (image, *layers)
            ]
            conditions = tasks.create_task(
                self.encode_prompts(prompt, self.negative_prompt())
            )
        prepared = conditions.result() | {
            "image_size": size,
            "image_latents": source.result(),
            "clean_latents": torch.cat([job.result() for job in frames], dim=1),
            "num_layers": len(layers),
        }
        return prepared | {"key": row["key"], "cost": self.cost(prepared)}

    async def prepare_inference_row(self, row: Row) -> Row:
        """The source image decides the size. The row keeps it resized."""
        require(row, "clean_image")
        preset = self.preset
        image = preset.resize_image(row["clean_image"])
        prompt = await self.caption(row, image, self.caption_prompt)
        layers = row.get("num_layers")
        async with asyncio.TaskGroup() as tasks:
            source = tasks.create_task(
                preset.encode_latents(image, preset.condition_posterior)
            )
            conditions = tasks.create_task(
                self.encode_prompts(
                    prompt, self.negative_prompt(row.get("negative_prompt"))
                )
            )
        return (
            row
            | conditions.result()
            | {
                "clean_image": image,
                "image_size": (image.shape[2], image.shape[3]),
                "image_latents": source.result(),
                "num_layers": self.default_num_layers if layers is None else layers,
            }
        )

    def cost(self, row: Row) -> int:
        """The source image and the generated frames share one sequence."""
        frames = row["num_layers"] + 1
        return super().cost(row) + frames * self.preset.tokens(row["image_size"])

    def initialize_latents(self, row: Row, seed: int) -> Row:
        noise = self.preset.noise(row["image_size"], seed, row["num_layers"] + 1)
        return row | {"noisy_latents": noise}

    async def decode_output(self, latents: Tensor, row: Row) -> Row:
        """`base_image` and the `layer_images` in order; `clean_image` packs
        them into one image."""
        images = await self.preset.decode_latents(latents, row["image_size"])
        base, *layers = images.split(1)
        return Row(
            clean_image=merge_images([base, *layers]),
            base_image=base,
            layer_images=tuple(layers),
        )

    def annotate_output(self, decoded: Row, row: Row) -> Tensor:
        """The base image and the layers, bordered and numbered."""
        images: list[Tensor] = [decoded["base_image"], *decoded["layer_images"]]
        return merge_images(images, border_width=4, draw_labels=True)


if __name__ == "__main__":
    from collections.abc import Sequence
    from typing import Any

    from rich import print

    from flow_control.fc2.llm import ChatOptions, LLMClient
    from flow_control.fc2.models.latents import pack
    from flow_control.fc2.processors import base as package
    from flow_control.fc2.processors.vaes.identity import IdentityVAE
    from flow_control.fc2.runtime import Entry, Runtime

    @package.preset_registry.register("toy")
    class _Toy(package.BasePreset):
        """Pixels as latents; a prompt's length as its embeddings."""

        type: Literal["toy"] = "toy"
        vae_scale_factor: int = 1
        latent_channels: int = 3
        multiple_of: int = 8

        async def encode_prompt(
            self,
            prompt: str,
            images: Sequence[Tensor] = (),
            system_prompt: str | None = None,
        ) -> Row:
            return Row(prompt_embeds=torch.zeros(1, len(prompt), 4))

    class _Captioner(LLMClient):
        async def chat_completion(
            self, messages: list[dict[str, Any]], options: ChatOptions | None = None
        ) -> dict[str, Any]:
            assert messages[1]["content"][1]["text"] == QWEN_LAYERED_CAPTION_EN
            return {"choices": [{"message": {"content": "a poster"}}]}

    class _Check(Entry):
        async def main(self) -> None:
            g = torch.Generator().manual_seed(0)
            image = torch.rand(1, 3, 20, 30, generator=g)
            layers = (torch.rand(1, 3, 10, 12, generator=g), image[..., :16, :])
            task = QwenImageLayeredProcessor.model_validate(
                {"preset": "toy", "llm": "llm", "default_num_layers": 3}
            )
            # A training row: the source and each layer, fit to it, in one sequence.
            row = await task.prepare_training_row(
                Row(key="a", clean_image=image, layer_images=layers)
            )
            assert row["prompt"] == "a poster" and row["num_layers"] == 2
            assert row["image_size"] == (16, 32) and row["clean_latents"].shape == (1, 384, 12)  # fmt: skip
            assert torch.equal(row["clean_latents"][:, :128], row["image_latents"])
            assert row["cost"] == 4 * 128 + len("a poster")
            # A request without num_layers takes the default; zero is kept.
            asked = await task.prepare_inference_row(Row(key="b", clean_image=image))
            assert asked["num_layers"] == 3 and asked["clean_image"].shape == (1, 3, 16, 32)  # fmt: skip
            assert task.cost(asked) == 5 * 128 + len("a poster")
            none = await task.prepare_inference_row(
                Row(key="c", prompt="p", clean_image=image, num_layers=0)
            )
            assert none["num_layers"] == 0 and none["prompt"] == "p"
            noise = task.initialize_latents(asked, seed=1)["noisy_latents"]
            assert noise.shape == (1, 4 * 128, 12)
            # Decoding splits the frames in order; the clean image packs them.
            frames = [torch.rand(1, 3, 16, 32, generator=g) for _ in range(5)]
            latents = torch.cat([pack(x * 2 - 1, 2) for x in frames], dim=1)
            decoded = await task.decode_output(latents, asked)
            assert len(decoded["layer_images"]) == 4
            for frame, out in zip(
                frames, (decoded["base_image"], *decoded["layer_images"]), strict=True
            ):
                torch.testing.assert_close(out, frame)
            assert decoded["clean_image"][0, 0].numel() >= 5 * 16 * 32
            preview = task.annotate_output(decoded, asked)
            assert preview.shape[1] == 3 and preview[0, 0].numel() >= 5 * 16 * 32
            try:
                await task.prepare_training_row(Row(key="d", clean_image=image))
            except ValueError as error:
                assert "'d' needs layer_images" in str(error), error
            else:
                raise AssertionError("a training row needs its layers")

    Runtime(
        device="cpu",
        actors={
            "vae": IdentityVAE(dtype="float32", scaling=1.0),
            "llm": _Captioner(endpoint="http://unused/v1"),
        },
        entry=_Check(),
    ).run()
    print("[green]qwen_layered: rows, cost, noise frames and layer decoding ok[/green]")
