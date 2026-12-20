"""Text and image to image: edit or compose from reference images by a prompt."""

import asyncio
from collections.abc import Sequence
from typing import ClassVar, Literal

from torch import Tensor

from flow_control.fc2.runtime import Row
from flow_control.utils.logging import get_logger, warn_once
from flow_control.utils.merge_images import merge_images
from flow_control.utils.resize import (
    resize_to_closest_resolution,
    resize_to_multiple_of,
)
from flow_control.utils.tensor import ensure_alpha_channel, remove_alpha_channel

from ..base import BaseProcessor, _local, require, task_registry
from ..prompts.enhance import reply_field
from ..prompts.templates import DEFAULT_TIE_ENHANCE, PromptStr

logger = get_logger(__name__)


@task_registry.register("tie")
class TIEProcessor(BaseProcessor):
    """`reference_latents` encode the references with `condition_posterior`,
    `reference_sizes` keep their pixel sizes; both are tuples in reference order.
    The prompt and, under `negative_with_images`, the negative prompt are
    encoded together with the references."""

    task: Literal["tie"] = "tie"
    enable_enhance: bool = False
    """Have `llm` rewrite every prompt, looking at the references, before encoding."""
    tie_enhance_prompt: PromptStr = DEFAULT_TIE_ENHANCE
    enhance_json_field: str | None = None
    """Read the rewrite from this field of a JSON reply."""
    negative_with_images: bool = False
    """Encode the negative prompt together with the reference images. Models
    whose unconditional pass still conditions on the references (e.g.
    HiDream-O1) need this so the negative stays consistent with the positive
    row's image tensors."""
    max_reference_images: int = 0
    """Keep the first this many references and discard the rest; 0 keeps all."""
    reference_image_resize_mode: Literal["multiple_of", "list", "match_latent"] = (
        "match_latent"
    )
    """How references are sized unless the preset sizes them: to multiples of
    the preset's `multiple_of`, to the closest of its `preferred_resolutions`,
    or to the generated image's size."""
    posterior_fields: ClassVar[tuple[str, ...]] = ("clean_latents", "reference_latents")

    def trim(self, references: Sequence[Tensor]) -> Sequence[Tensor]:
        limit = self.max_reference_images
        if limit > 0 and len(references) > limit:
            warn_once(
                logger,
                f"Provided {len(references)} reference images, but max_reference_images "
                f"is set to {limit}. Discarding extra reference images.",
            )
            return references[:limit]
        return references

    def resize_references(
        self, references: Sequence[Tensor], image_size: tuple[int, int]
    ) -> tuple[Tensor, ...]:
        """The references as the preset sizes them, else by `reference_image_resize_mode`."""
        preset = self.preset
        if (
            sized := preset.resize_reference_images(references, image_size)
        ) is not None:
            return tuple(sized)
        if self.reference_image_resize_mode == "match_latent":
            return tuple(preset.resize_to(image, image_size) for image in references)
        if self.reference_image_resize_mode == "list":
            return tuple(
                resize_to_closest_resolution(
                    _local(image), preset.preferred_resolutions
                )
                for image in references
            )
        return tuple(
            resize_to_multiple_of(
                _local(image), multiple=preset.multiple_of, no_upscale=preset.no_upscale
            )
            for image in references
        )

    async def enhance_prompt(self, prompt: str, references: Sequence[Tensor]) -> str:
        """The prompt that is encoded: rewritten when enabled."""
        if not self.enable_enhance:
            return prompt
        prompt = await self.chat_completion(
            self.preset.enhance_input(prompt), references, self.tie_enhance_prompt
        )
        if self.enhance_json_field is not None:
            prompt = reply_field(prompt, self.enhance_json_field)
        return prompt

    async def conditions(
        self, prompt: str, negative: str | None, references: tuple[Tensor, ...]
    ) -> Row:
        """The conditions of the prompt and the negative, and the references'
        latents and sizes."""
        preset = self.preset
        async with asyncio.TaskGroup() as tasks:
            latents = [
                tasks.create_task(
                    preset.encode_latents(image, preset.condition_posterior)
                )
                for image in references
            ]
            text = tasks.create_task(
                self.encode_prompts(
                    prompt,
                    negative,
                    references,
                    references if self.negative_with_images else (),
                )
            )
        return text.result() | {
            "reference_latents": tuple(job.result() for job in latents),
            "reference_sizes": tuple(
                (image.shape[2], image.shape[3]) for image in references
            ),
        }

    async def prepare_training_row(self, row: Row) -> Row:
        require(row, "prompt", "clean_image", "reference_images")
        preset = self.preset
        references = self.trim(row["reference_images"])
        image = preset.resize_image(row["clean_image"])
        size = (image.shape[2], image.shape[3])
        references = self.resize_references(references, size)
        prompt = await self.enhance_prompt(row["prompt"], references)
        async with asyncio.TaskGroup() as tasks:
            clean = tasks.create_task(
                preset.encode_latents(image, preset.target_posterior)
            )
            conditions = tasks.create_task(
                self.conditions(prompt, self.negative_prompt(), references)
            )
        prepared = conditions.result() | {
            "image_size": size,
            "clean_latents": clean.result(),
        }
        return prepared | {"key": row["key"], "cost": self.cost(prepared)}

    async def prepare_inference_row(self, row: Row) -> Row:
        """Without `image_size`, the first reference fit to the preset's
        resolutions decides the size, else `default_resolution`. The row keeps
        the resized references."""
        require(row, "prompt", "reference_images")
        references = self.trim(row["reference_images"])
        if (size := row.get("image_size")) is None:
            if references:
                first = self.preset.resize_image(references[0])
                references = (first, *references[1:])
                size = (first.shape[2], first.shape[3])
            else:
                size = self.preset.default_resolution
        references = self.resize_references(references, size)
        prompt = await self.enhance_prompt(row["prompt"], references)
        conditions = await self.conditions(
            prompt, self.negative_prompt(row.get("negative_prompt")), references
        )
        return row | conditions | {"reference_images": references, "image_size": size}

    def cost(self, row: Row) -> int:
        tokens = self.preset.tokens
        return super().cost(row) + sum(tokens(size) for size in row["reference_sizes"])

    def annotate_output(self, decoded: Row, row: Row) -> Tensor:
        """The references beside the output, bordered and numbered. References
        take the output's device and alpha channel."""
        image = decoded["clean_image"]
        if not (references := row.get("reference_images")):
            return image
        adapt = ensure_alpha_channel if image.shape[1] == 4 else remove_alpha_channel
        shown = [adapt(reference.to(image.device)) for reference in references]
        return merge_images([*shown, image], border_width=4, draw_labels=True)


if __name__ == "__main__":
    import json
    from typing import Any

    import torch
    from rich import print

    from flow_control.fc2.llm import ChatOptions, LLMClient
    from flow_control.fc2.models.latents import pack
    from flow_control.fc2.processors import base as package
    from flow_control.fc2.processors.vaes.identity import IdentityVAE
    from flow_control.fc2.runtime import Entry, Runtime

    @package.preset_registry.register("toy")
    class _Toy(package.BasePreset):
        """Pixels as latents; a prompt's bytes as its embeddings, beside the
        number of images it was encoded with."""

        type: Literal["toy"] = "toy"
        vae_scale_factor: int = 1
        latent_channels: int = 3
        multiple_of: int = 8
        default_resolution: tuple[int, int] = (16, 24)
        preferred_resolutions: list[tuple[int, int]] = [(16, 16), (8, 24)]

        async def encode_prompt(
            self,
            prompt: str,
            images: Sequence[Tensor] = (),
            system_prompt: str | None = None,
        ) -> Row:
            return Row(
                prompt_embeds=torch.tensor([[[*prompt.encode()]]]).mT.float(),
                images=torch.tensor([len(images)]),
            )

        def enhance_input(self, prompt: str) -> str:
            return f"edit: {prompt}"

    @package.preset_registry.register("toy_sized")
    class _Sized(_Toy):
        """A release that sizes references itself: a centre 8 x 8 crop."""

        type: Literal["toy_sized"] = "toy_sized"

        def resize_reference_images(
            self, images: Sequence[Tensor], image_size: tuple[int, int]
        ) -> list[Tensor]:
            return [image[..., :8, :8] for image in images]

    class _Writer(LLMClient):
        """Rewrites answer in JSON and count the images they were shown."""

        async def chat_completion(
            self, messages: list[dict[str, Any]], options: ChatOptions | None = None
        ) -> dict[str, Any]:
            assert messages[0]["content"] == DEFAULT_TIE_ENHANCE
            user = messages[1]["content"]  # a plain string without images
            parts = [{"text": user}] if isinstance(user, str) else user
            answer = f"{parts[-1]['text']} ({len(parts) - 1} images)"
            content = json.dumps({"prompt": answer})
            return {"choices": [{"message": {"content": content}}]}

    def text(embeds: Tensor) -> str:
        return bytes(embeds[0, :, 0].int().tolist()).decode()

    class _Check(Entry):
        async def main(self) -> None:
            g = torch.Generator().manual_seed(0)
            refs = (
                torch.rand(1, 3, 20, 30, generator=g),
                torch.rand(1, 4, 12, 40, generator=g),
                torch.rand(1, 3, 33, 17, generator=g),
            )
            config = {"preset": "toy", "save_negative": True}
            tie = TIEProcessor.model_validate(config | {"max_reference_images": 2})
            # The first reference decides the size and every one matches it.
            row = await tie.prepare_inference_row(
                Row(key="a", prompt="hat", reference_images=refs)
            )
            assert row["image_size"] == (16, 32) and len(row["reference_images"]) == 2
            assert row["reference_sizes"] == ((16, 32), (16, 32))
            for image, latents in zip(
                row["reference_images"], row["reference_latents"], strict=True
            ):
                assert torch.equal(
                    latents, pack(remove_alpha_channel(image) * 2 - 1, 2)
                )
            assert text(row["prompt_embeds"]) == "hat" and row["images"] == 2
            assert text(row["negative"]["prompt_embeds"]) == " "
            assert row["negative"]["images"] == 0  # without negative_with_images
            assert tie.cost(row) == 3 * 128 + 3
            # The other modes size each reference on its own.
            sizes = {
                "multiple_of": ((16, 32), (16, 40), (32, 16)),
                "list": ((16, 16), (8, 24), (16, 16)),
            }
            for mode, expected in sizes.items():
                sized = await TIEProcessor.model_validate(
                    config | {"reference_image_resize_mode": mode}
                ).prepare_inference_row(
                    Row(key="b", prompt="hat", reference_images=refs, image_size=(8, 8))
                )
                assert sized["reference_sizes"] == expected, (mode, sized)
            # A release's own sizing wins over the mode.
            sized = await TIEProcessor.model_validate(
                {"preset": "toy_sized", "reference_image_resize_mode": "list"}
            ).prepare_inference_row(Row(key="c", prompt="hat", reference_images=refs))
            assert sized["reference_sizes"] == ((8, 8),) * 3
            # No references: the default size. Rewrites see the references and
            # the release's wrapping; the negative may see them too.
            rich = TIEProcessor.model_validate(
                config
                | {
                    "llm": "llm",
                    "enable_enhance": True,
                    "enhance_json_field": "prompt",
                    "negative_with_images": True,
                }
            )
            empty = await rich.prepare_inference_row(
                Row(key="d", prompt="cat", reference_images=())
            )
            assert empty["image_size"] == (16, 24) and empty["reference_latents"] == ()
            assert empty["prompt"] == "edit: cat (0 images)"
            trained = await rich.prepare_training_row(
                Row(key="e", prompt="cat", clean_image=refs[0], reference_images=refs)
            )
            assert trained["prompt"] == "edit: cat (3 images)"
            assert trained["images"] == 3 and trained["negative"]["images"] == 3
            assert trained["clean_latents"].shape == (1, 128, 12)
            assert "reference_images" not in trained
            assert trained["cost"] == 4 * 128 + len(trained["prompt"])
            # The preview puts the references beside the output, in its channels.
            preview = tie.annotate_output(
                Row(clean_image=torch.rand(1, 3, 16, 32)), row
            )
            assert preview.shape[1] == 3 and preview[0, 0].numel() >= 3 * 16 * 32

    Runtime(
        device="cpu",
        actors={
            "vae": IdentityVAE(dtype="float32", scaling=1.0),
            "llm": _Writer(endpoint="http://unused/v1"),
        },
        entry=_Check(),
    ).run()
    print(
        "[green]tie: trimming, reference sizing, rewrites, negatives, cost ok[/green]"
    )
