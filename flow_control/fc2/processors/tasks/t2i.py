"""Text to image: a prompt, and for training the image it describes."""

import asyncio
from typing import Literal

from flow_control.fc2.runtime import Row

from ..base import BaseProcessor, require, task_registry
from ..prompts.enhance import reply_field
from ..prompts.templates import DEFAULT_T2I_CAPTION, DEFAULT_T2I_ENHANCE, PromptStr


@task_registry.register("t2i")
class TextToImageProcessor(BaseProcessor):
    task: Literal["t2i"] = "t2i"
    caption_prompt: PromptStr = DEFAULT_T2I_CAPTION
    """What `llm` is asked about a training image that comes without a prompt."""
    enable_enhance: bool = False
    """Have `llm` rewrite every prompt, captions included, before encoding."""
    t2i_enhance_prompt: PromptStr = DEFAULT_T2I_ENHANCE
    enhance_json_field: str | None = None
    """Read the rewrite from this field of a JSON reply."""
    prepend_trigger_words: str | None = None
    """Put in front of every prompt that does not start with it already."""

    async def enhance_prompt(self, prompt: str) -> str:
        """The prompt that is encoded: rewritten when enabled, then with the
        trigger words."""
        if self.enable_enhance:
            prompt = await self.chat_completion(
                prompt, system_prompt=self.t2i_enhance_prompt
            )
            if self.enhance_json_field is not None:
                prompt = reply_field(prompt, self.enhance_json_field)
        trigger = self.prepend_trigger_words
        if trigger is not None and not prompt.startswith(trigger):
            prompt = trigger + prompt
        return prompt

    async def prepare_training_row(self, row: Row) -> Row:
        require(row, "clean_image")
        preset = self.preset
        image = preset.resize_image(row["clean_image"])
        caption = await self.caption(row, image, self.caption_prompt)
        prompt = await self.enhance_prompt(caption)
        async with asyncio.TaskGroup() as tasks:
            latents = tasks.create_task(
                preset.encode_latents(image, preset.target_posterior)
            )
            conditions = tasks.create_task(
                self.encode_prompts(prompt, self.negative_prompt())
            )
        prepared = conditions.result() | {
            "image_size": (image.shape[2], image.shape[3]),
            "clean_latents": latents.result(),
        }
        return prepared | {"key": row["key"], "cost": self.cost(prepared)}

    async def prepare_inference_row(self, row: Row) -> Row:
        require(row, "prompt")
        conditions = await self.encode_prompts(
            await self.enhance_prompt(row["prompt"]),
            self.negative_prompt(row.get("negative_prompt")),
        )
        size = row.get("image_size") or self.preset.default_resolution
        return row | conditions | {"image_size": size}


if __name__ == "__main__":
    import json
    from collections.abc import Sequence
    from typing import Any

    import torch
    from rich import print
    from torch import Tensor

    from flow_control.fc2.llm import ChatOptions, LLMClient
    from flow_control.fc2.processors import base as package
    from flow_control.fc2.processors.vaes.identity import IdentityVAE
    from flow_control.fc2.runtime import Entry, Runtime

    @package.preset_registry.register("toy")
    class _Toy(package.BasePreset):
        """Pixels as latents, a prompt's bytes as its embeddings."""

        type: Literal["toy"] = "toy"
        vae_scale_factor: int = 1
        latent_channels: int = 3
        multiple_of: int = 8
        default_resolution: tuple[int, int] = (16, 24)

        async def encode_prompt(
            self,
            prompt: str,
            images: Sequence[Tensor] = (),
            system_prompt: str | None = None,
        ) -> Row:
            return Row(prompt_embeds=torch.tensor([[[*prompt.encode()]]]).mT.float())

    class _Writer(LLMClient):
        """Captions name the image count; rewrites answer in JSON."""

        async def chat_completion(
            self, messages: list[dict[str, Any]], options: ChatOptions | None = None
        ) -> dict[str, Any]:
            system, user = messages[0]["content"], messages[1]["content"]
            if system == DEFAULT_T2I_ENHANCE:
                answer = json.dumps({"prompt": f"rich {user}"})
            else:
                answer = f"a photo ({len(user) - 1} image)"
            content = f"<think>{system[:9]}</think>\n{answer}"
            return {"choices": [{"message": {"content": content}}]}

    def text(embeds: Tensor) -> str:
        return bytes(embeds[0, :, 0].int().tolist()).decode()

    class _Check(Entry):
        async def main(self) -> None:
            image = torch.rand(1, 3, 20, 30, generator=torch.Generator().manual_seed(0))
            rich = TextToImageProcessor.model_validate(
                {
                    "preset": "toy",
                    "llm": "llm",
                    "enable_enhance": True,
                    "enhance_json_field": "prompt",
                    "prepend_trigger_words": "tok, ",
                    "save_negative": True,
                }
            )
            # Captioned, then rewritten, then marked: the effective prompt.
            row = await rich.prepare_training_row(Row(key="a", clean_image=image))
            assert row["prompt"] == "tok, rich a photo (1 image)", row["prompt"]
            assert text(row["prompt_embeds"]) == row["prompt"]
            assert text(row["negative"]["prompt_embeds"]) == " "
            assert row["image_size"] == (16, 32)  # 20 x 30 snapped to multiples of 8
            assert row["clean_latents"].shape == (1, 128, 12)
            assert row["cost"] == 128 + len(row["prompt"])
            # A request keeps its fields; a negative needs save_negative.
            request = Row(key="b", prompt="tok, a dog", negative_prompt="", seed=3)
            plain = TextToImageProcessor.model_validate({"preset": "toy"})
            asked = await plain.prepare_inference_row(request)
            assert asked["image_size"] == (16, 24) and asked["seed"] == 3
            assert asked["prompt"] == "tok, a dog" and "negative" not in asked
            marked = await rich.prepare_inference_row(request | {"image_size": (8, 8)})
            assert marked["prompt"] == "tok, rich tok, a dog"
            assert marked["image_size"] == (8, 8)
            assert text(marked["negative"]["prompt_embeds"]) == " "

    Runtime(
        device="cpu",
        actors={
            "vae": IdentityVAE(dtype="float32", scaling=1.0),
            "llm": _Writer(endpoint="http://unused/v1"),
        },
        entry=_Check(),
    ).run()
    print("[green]t2i: captions, rewrites, trigger words and negatives ok[/green]")
