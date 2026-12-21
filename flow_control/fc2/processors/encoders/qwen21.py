"""Qwen-Image 2.1's text encoder: Qwen3-VL over the release's own prompt
templates, as `QwenImage21Pipeline.encode_prompt` reads it."""

import asyncio
from typing import TYPE_CHECKING, Literal, cast

import torch
from PIL import Image
from pydantic import PrivateAttr
from torch import Tensor

from flow_control.fc2.models.frozen import FrozenModel
from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import Row, actor_registry, host, op, upload
from flow_control.utils.tensor import tensor_to_pil

from .base import Encoder

if TYPE_CHECKING:
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import (
        QwenImage21Pipeline,
    )
    from transformers import Qwen3VLModel


_PROCESSOR = {"padding": True, "padding_side": "left", "return_tensors": "pt"}
"""The pipeline's processor options. One setting for every call, so threads
that tokenize at once cannot change each other's padding."""


@actor_registry.register("qwen21_encoder")
class QwenImage21Encoder(FrozenModel, Encoder):
    """The prompt, and the references before it, in the pipeline's chat
    template; the last decoder layer before the final norm, without the system
    turn. Returns `prompt_embeds` `[1, L, hidden]`, the bool `image_pad_mask`
    `[1, L]` that marks the references' slots, and `prompt_embeds_mask` None,
    since one prompt has no padding. An RGBA reference is seen over white.
    The template has its own system turn: `system_prompt` is ignored."""

    type: Literal["qwen21_encoder"] = "qwen21_encoder"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="Qwen/Qwen-Image-2.1", subfolder="text_encoder"
    )
    processor_subfolder: str = "processor"
    """Where the release keeps its `Qwen3VLProcessor`."""

    _pipeline: "QwenImage21Pipeline | None" = PrivateAttr(default=None)

    @property
    def pipeline(self) -> "QwenImage21Pipeline":
        """The release's templates, the system turn's length and the processor."""
        if self._pipeline is None:
            raise RuntimeError(f"{self.name} processor is not loaded")
        return self._pipeline

    def load(self) -> None:
        from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import (
            QwenImage21Pipeline,
        )
        from transformers import Qwen3VLModel, Qwen3VLProcessor

        processor = self.loader.companion(
            Qwen3VLProcessor,
            self.processor_subfolder,
            # AutoTokenizer would look for a model config in this folder.
            tokenizer_type="qwen2",
        )
        # Nothing but the processor: the pipeline derives its templates from it.
        self._pipeline = QwenImage21Pipeline(
            # Diffusers accepts absent components; its annotations omit None.
            scheduler=None,
            vae=None,  # ty: ignore[invalid-argument-type]
            text_encoder=None,  # ty: ignore[invalid-argument-type]
            processor=processor,
            transformer=None,  # ty: ignore[invalid-argument-type]
        )
        network = self.loader.build(Qwen3VLModel)
        # The transformer reads the last decoder layer before the final norm,
        # which transformers 5 puts last in `hidden_states` after the norm. As
        # the pipeline does, make the norm return its input.
        network.language_model.norm.register_forward_hook(
            lambda module, args, output: args[0]
        )
        self.install(network)

    def close(self) -> None:
        self._pipeline = None
        super().close()

    async def conditions(
        self, prompt: str, images: tuple[Tensor, ...], system_prompt: str | None
    ) -> Row:
        pictures = [await host(image) for image in images]
        inputs = await asyncio.to_thread(self._inputs, prompt, pictures)
        return await self._encode(inputs["input_ids"].shape[1], inputs)

    def _inputs(self, prompt: str, images: list[Tensor]) -> Row:
        """Worker thread. Host tensors of the whole template."""
        pipeline = self.pipeline
        # Qwen has no bos token: an empty prompt would leave nothing to read.
        prompt = prompt or " "
        if not images:
            text = pipeline.prompt_template_t2i.format(prompt)
            return Row(pipeline.processor(text=[text], **_PROCESSOR))
        first = "<image1><|vision_start|><|image_pad|><|vision_end|>"
        placeholders = first + "".join(
            f" <image{i}><|vision_start|><|image_pad|><|vision_end|>"
            for i in range(2, len(images) + 1)
        )
        text = pipeline.prompt_template_ti2i.replace(first, placeholders)
        pictures = []
        for image in images:
            picture = tensor_to_pil(image)
            if picture.mode == "RGBA":
                # Trained with the alpha composited over white; the VAE still
                # reads all four channels.
                white = Image.new("RGB", picture.size, (255, 255, 255))
                white.paste(picture, mask=picture.getchannel("A"))
                picture = white
            pictures.append(picture)
        inputs = pipeline.processor(
            text=[text.format(prompt)], images=pictures, **_PROCESSOR
        )
        return Row(inputs)

    @op.batch(limit="micro_batch_size")
    @torch.no_grad()
    def _encode(self, length: int, prompts: list[Row]) -> list[Row]:
        """Prompts of one token length share a forward. Their images follow in
        the same order, so each prompt's slots find its own pictures."""

        def device(key: str, rows: list[Row]) -> Tensor | None:
            joined = [row[key] for row in rows]
            return upload(torch.cat(joined), self.device) if joined else None

        pictures = [row for row in prompts if "pixel_values" in row]
        ids = upload(torch.cat([row["input_ids"] for row in prompts]), self.device)
        hidden = (
            cast("Qwen3VLModel", self.model)(
                input_ids=ids,
                attention_mask=device("attention_mask", prompts),
                mm_token_type_ids=device("mm_token_type_ids", prompts),
                pixel_values=device("pixel_values", pictures),
                image_grid_thw=device("image_grid_thw", pictures),
                output_hidden_states=True,
                use_cache=False,
            )
            .hidden_states[-1]
            .split(1)
        )
        pipeline = self.pipeline
        start, image = pipeline._drop_idx, pipeline._img_token_id
        return [
            Row(
                prompt_embeds=x[:, start:],
                prompt_embeds_mask=None,
                image_pad_mask=i[None, start:] == image,
            )
            for x, i in zip(hidden, ids, strict=True)
        ]


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    from rich import print
    from transformers import (
        Qwen3VLConfig,
        Qwen3VLForConditionalGeneration,
        Qwen3VLProcessor,
    )

    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    REPOSITORY = "Qwen/Qwen-Image-2.1"

    class _Check(Entry):
        encoder: ActorName[QwenImage21Encoder] = Binding("encoder", QwenImage21Encoder)

        async def main(self) -> None:
            encoder = self.encoder.get()
            sizes: list[int] = []
            encoder.model.register_forward_pre_hook(
                lambda module, args, kwargs: sizes.append(len(kwargs["input_ids"])),
                with_kwargs=True,
            )
            rng = torch.Generator().manual_seed(0)
            # At least the processor's 256 x 256 pixels, on its 32-pixel grid.
            a = torch.rand(1, 3, 256, 384, generator=rng)
            b = torch.rand(1, 4, 384, 256, generator=rng)
            prompt = "Put the cat from image 1 on the sofa in image 2."
            text = await encoder.encode(prompt)
            assert text["prompt_embeds_mask"] is None
            assert not text["image_pad_mask"].any()
            assert text["image_pad_mask"].shape == text["prompt_embeds"].shape[:2]
            # Two prompts of one length share a forward, each with its images.
            together = await asyncio.gather(
                encoder.encode(prompt, (a, b)), encoder.encode(prompt, (b, a))
            )
            for row, images in zip(together, [(a, b), (b, a)], strict=True):
                alone = await encoder.encode(prompt, images)
                for key in ("prompt_embeds", "image_pad_mask"):
                    torch.testing.assert_close(row[key], alone[key])
            assert sizes == [1, 2, 1, 1], sizes
            # 8 x 12 slots of 32 pixels each, plus the "<imageN>" and vision
            # start and end tokens around them.
            slots = together[0]["image_pad_mask"]
            assert int(slots.sum()) == 2 * 96, slots
            extra = (
                together[0]["prompt_embeds"].shape[1] - text["prompt_embeds"].shape[1]
            )
            assert extra > 2 * 96, extra
            # The RGBA reference is seen over white, not as its colours alone.
            opaque = b[:, :3]
            seen = await encoder.encode(prompt, (a, opaque))
            assert not torch.allclose(
                seen["prompt_embeds"], together[0]["prompt_embeds"]
            )
            # The empty prompt reads as one space.
            empty, space = await encoder.encode(""), await encoder.encode(" ")
            torch.testing.assert_close(empty["prompt_embeds"], space["prompt_embeds"])

    # A tiny Qwen3-VL from the release's configuration, beside its processor.
    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        config = Qwen3VLConfig.from_pretrained(
            REPOSITORY, subfolder="text_encoder"
        ).to_dict()
        config["text_config"] |= {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
        }
        config["text_config"]["rope_parameters"]["mrope_section"] = [2, 1, 1]
        config["vision_config"] |= {
            "depth": 2,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 32,
            "deepstack_visual_indexes": [0],
        }
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            Qwen3VLForConditionalGeneration(
                Qwen3VLConfig.from_dict(config)
            ).save_pretrained(directory)
        Qwen3VLProcessor.from_pretrained(
            REPOSITORY, subfolder="processor", tokenizer_type="qwen2"
        ).save_pretrained(f"{directory}/processor")
        Runtime(
            device="cpu",
            actors={
                "encoder": QwenImage21Encoder(
                    loader=ModelLoader(pretrained_model_id=directory, dtype="float32"),
                    micro_batch_size=2,
                )
            },
            entry=_Check(),
            batch_wait_seconds=1,
        ).run()
    print("[green]qwen21_encoder: slots, batched and single encodes agree[/green]")
