"""Qwen2.5-VL's last hidden state over a chat template with images, as Qwen-Image,
Qwen-Image-Edit and LongCat-Image read it."""

import asyncio
import math
import re
from typing import TYPE_CHECKING, Literal, cast

import torch
from PIL import Image
from pydantic import PositiveInt, PrivateAttr
from torch import Tensor

from flow_control.fc2.models.frozen import FrozenModel
from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import Row, actor_registry, host, op, upload
from flow_control.utils.tensor import remove_alpha_channel, tensor_to_pil

from .base import Encoder

if TYPE_CHECKING:
    from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2VLProcessor


@actor_registry.register("qwen25vl")
class Qwen25VLEncoder(FrozenModel, Encoder):
    type: Literal["qwen25vl"] = "qwen25vl"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="Qwen/Qwen-Image", subfolder="text_encoder"
    )
    vl_processor: ModelLoader = ModelLoader(
        pretrained_model_id="Qwen/Qwen-Image-Edit", subfolder="processor"
    )
    """Tokenizer and image processor. The repositories of the T2I networks ship
    no image processor, so this one names its own."""

    chat_template: str = "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    image_template: str = "Picture {index}: <|vision_start|><|image_pad|><|vision_end|>"
    split_quotation: bool = False
    """Tokenize every character between a pair of `quote_pairs` on its own."""
    quote_pairs: tuple[tuple[str, str], ...] = (
        ("“", "”"),
        ("‘", "’"),
        ('"', '"'),
        ("'", "'"),
    )
    drop_suffix_tokens: bool = False
    """Also drop the template after the prompt from the output."""
    tokenizer_max_length: int = 1024
    """Token budget of the prompt text alone; 0 for none."""
    keep_padding_tokens: bool = False
    """Pad the prompt text to `tokenizer_max_length`. The padding is masked in
    the network and kept in the output."""

    resize_mode: Literal["none", "scale", "pixels"] = "pixels"
    """How the network sees an image: as given, scaled down by `image_scale`,
    or resized to about `image_pixels` in multiples of `image_multiple`."""
    image_pixels: PositiveInt = 384 * 384
    image_multiple: PositiveInt = 32
    image_scale: PositiveInt = 2

    _processor: "Qwen2VLProcessor | None" = PrivateAttr(default=None)
    # The tokenizer keeps its padding and truncation settings from one call to
    # the next, and the parts of one prompt use different settings.
    _tokenizing: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)

    @property
    def processor(self) -> "Qwen2VLProcessor":
        if self._processor is None:
            raise RuntimeError(f"{self.name} processor is not loaded")
        return self._processor

    def load(self) -> None:
        from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2VLProcessor

        processor = self.vl_processor.companion(
            Qwen2VLProcessor,
            self.vl_processor.subfolder,
            # The folder lacks the model config that AutoTokenizer reads.
            tokenizer_type="qwen2",
        )
        # The prompt arrives as split words, apart from its image placeholders,
        # which this check miscounts.
        processor._check_special_mm_tokens = lambda *args, **kwargs: None
        self._processor = processor
        self.install(self.loader.build(Qwen2_5_VLForConditionalGeneration))

    def close(self) -> None:
        self._processor = None
        super().close()

    async def conditions(
        self, prompt: str, images: tuple[Tensor, ...], system_prompt: str | None
    ) -> Row:
        pictures = [await host(image) for image in images]
        async with self._tokenizing:
            inputs, kept = await asyncio.to_thread(
                self._inputs, prompt, pictures, system_prompt
            )
        hidden = await self._encode(inputs["input_ids"].shape[1], (inputs, kept))
        return Row(prompt_embeds=hidden)

    # ----------------------------- Worker thread ----------------------------- #

    def _split_quotation(self, prompt: str) -> list[tuple[str, bool]]:
        """The prompt in order, each part marked whether it is quoted."""
        patterns = []
        for q1, q2 in self.quote_pairs:
            # An apostrophe inside a word opens no quote.
            guard = "(?<![a-zA-Z])" if q1 == "'" else ""
            patterns.append(f"{guard}{re.escape(q1)}.*?{re.escape(q2)}")
        parts = re.split(f"({'|'.join(patterns)})", prompt)
        return [
            (
                part,
                len(part) >= 2
                and any(
                    part.startswith(a) and part.endswith(b) for a, b in self.quote_pairs
                ),
            )
            for part in parts
            if part
        ]

    def _words(self, prompt: str) -> list[str]:
        if not self.split_quotation:
            return [prompt]
        words = []
        for part, quoted in self._split_quotation(prompt):
            if quoted:
                words.extend(part)
            else:
                words.append(part)
        return words

    def _vl_image(self, image: Tensor) -> Image.Image:
        """The network's view of a `[1, C, H, W]` image, resized with PIL Lanczos
        as the official pipelines do. The processor rescales by 1/255, so it
        gets 8-bit images."""
        pil = tensor_to_pil(remove_alpha_channel(image))
        if self.resize_mode == "none":
            return pil
        if self.resize_mode == "scale":
            size = (pil.width // self.image_scale, pil.height // self.image_scale)
        else:  # diffusers' calculate_dimensions, with image_multiple for its 32
            ratio = pil.width / pil.height
            width = math.sqrt(self.image_pixels * ratio)
            m = self.image_multiple
            size = (round(width / m) * m, round(width / ratio / m) * m)
        return pil.resize(size, Image.Resampling.LANCZOS)

    def _inputs(
        self, prompt: str, images: list[Tensor], system_prompt: str | None
    ) -> tuple[Row, slice]:
        """Host tensors of the whole template, and the positions to return."""
        processor = self.processor
        prefix, suffix = self.chat_template.split("{user}")
        prefix = prefix.format(system=system_prompt or "")
        whole = {"return_tensors": "pt"}
        words = {"is_split_into_words": True, "return_tensors": "pt"}
        limit = self.tokenizer_max_length
        parts = [processor(text=prefix, text_kwargs=whole)]
        if images:
            parts.append(
                processor(
                    images=[self._vl_image(image) for image in images],
                    text=[
                        self.image_template.format(index=i + 1)
                        for i in range(len(images))
                    ],
                    text_kwargs=words,
                    images_kwargs=whole,
                )
            )
        # The token budget covers the prompt text alone, as in LongCat's pipelines.
        parts.append(
            processor(
                text=self._words(prompt),
                text_kwargs=words
                | {
                    "padding": "max_length"
                    if self.keep_padding_tokens and limit > 0
                    else False,
                    "truncation": limit > 0,
                    "max_length": limit if limit > 0 else None,
                },
            )
        )
        parts.append(processor(text=suffix, text_kwargs=whole))
        inputs = {
            key: torch.cat([part[key] for part in parts], dim=1)
            for key in ("input_ids", "attention_mask", "mm_token_type_ids")
        }
        if images:
            inputs |= {key: parts[1][key] for key in ("pixel_values", "image_grid_thw")}
        stop = inputs["input_ids"].shape[1]
        if self.drop_suffix_tokens:
            stop -= parts[-1]["input_ids"].shape[1]
        return Row(inputs), slice(parts[0]["input_ids"].shape[1], stop)

    # ----------------------------- Device thread ----------------------------- #

    @op.batch(limit="micro_batch_size")
    @torch.no_grad()
    def _encode(self, length: int, prompts: list[tuple[Row, slice]]) -> list[Tensor]:
        """Prompts of one token length share a forward. Their images follow in
        the same order, so each prompt's positions find its own grids."""

        rows = [inputs for inputs, _ in prompts]
        ids, mask, kinds = (
            torch.cat([row[key] for row in rows])
            for key in ("input_ids", "attention_mask", "mm_token_type_ids")
        )
        rows = [row for row in rows if "pixel_values" in row]
        pixels, grids = (
            torch.cat([row[key] for row in rows]) if rows else None
            for key in ("pixel_values", "image_grid_thw")
        )
        network = cast("Qwen2_5_VLForConditionalGeneration", self.model).model
        # The mRoPE positions of Transformers 4.x, which the checkpoints were used
        # with. 5.x needs mm_token_type_ids for 3-D image positions, counts padding
        # in text-only input, and puts padding at position 0 (4.x: 1).
        positions, _ = network.get_rope_index(
            cast(torch.LongTensor, ids),
            cast(torch.IntTensor, kinds),
            cast(torch.LongTensor | None, grids),
            attention_mask=mask,
        )

        def device(x: Tensor | None) -> Tensor | None:
            return None if x is None else upload(x, self.device)

        # The decoder alone: the hidden states need no logits.
        hidden = network(
            input_ids=device(ids),
            attention_mask=device(mask),
            position_ids=device(positions.masked_fill(mask == 0, 1)),
            pixel_values=device(pixels),
            image_grid_thw=device(grids),
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states[-1]
        return [x[None, kept] for x, (_, kept) in zip(hidden, prompts, strict=True)]


if __name__ == "__main__":
    from tempfile import TemporaryDirectory
    from typing import Any

    from rich import print
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    longcat: dict[str, Any] = {
        "image_template": "<|vision_start|><|image_pad|><|vision_end|>",
        "split_quotation": True,
        "drop_suffix_tokens": True,
        "tokenizer_max_length": 48,
        "resize_mode": "scale",
        "keep_padding_tokens": True,
    }
    words = Qwen25VLEncoder(**longcat)._words("It's \u201cOK\u201d, 'no'")
    assert words == ["It's ", "\u201c", "O", "K", "\u201d", ", ", "'", "n", "o", "'"]

    class _Check(Entry):
        qwen: ActorName[Qwen25VLEncoder] = Binding("qwen", Qwen25VLEncoder)
        longcat: ActorName[Qwen25VLEncoder] = Binding("longcat", Qwen25VLEncoder)

        async def main(self) -> None:
            qwen, padded = self.qwen.get(), self.longcat.get()
            rng = torch.Generator().manual_seed(0)
            a, b = (torch.rand(1, 3, 200, 300, generator=rng) for _ in range(2))
            prompt = "Put the cat from Picture 1 on the sofa in Picture 2."
            text = (await qwen.encode(prompt))["prompt_embeds"]
            sizes = []
            qwen.model.get_submodule("model").register_forward_pre_hook(
                lambda module, args, kwargs: sizes.append(len(kwargs["input_ids"])),
                with_kwargs=True,
            )
            # Two prompts of one length share a forward, each with its own images.
            together = await asyncio.gather(
                qwen.encode(prompt, (a, b)), qwen.encode(prompt, (b, a))
            )
            for row, images in zip(together, [(a, b), (b, a)], strict=True):
                alone = (await qwen.encode(prompt, images))["prompt_embeds"]
                torch.testing.assert_close(row["prompt_embeds"], alone)
            assert sizes == [2, 1, 1], sizes
            pictures = together[0]["prompt_embeds"].shape[1] - text.shape[1]
            # 480 x 320 Lanczos, then the processor's 476 x 308 in 28-pixel merged
            # patches, besides the "Picture N:" text.
            assert pictures > 2 * 17 * 11, pictures
            # LongCat keeps the padded prompt and drops the template around it.
            plain = (await padded.encode(prompt))["prompt_embeds"]
            assert plain.shape[1] == 48, plain.shape
            seen = (await padded.encode(prompt, (a,)))["prompt_embeds"]
            # 150 x 100 at half scale, 140 x 112 for the processor, inside
            # <|vision_start|> and <|vision_end|>.
            assert seen.shape[1] == 48 + 2 + 5 * 4, seen.shape

    # A tiny Qwen2.5-VL from the real configuration, beside the real processor.
    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        config = Qwen2_5_VLConfig.from_pretrained(
            "Qwen/Qwen-Image", subfolder="text_encoder"
        ).to_dict()
        config["text_config"] |= {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "layer_types": ["full_attention"],
        }
        config["text_config"]["rope_parameters"]["mrope_section"] = [2, 3, 3]
        config["vision_config"] |= {
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 64,
            "fullatt_block_indexes": [0],
        }
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            Qwen2_5_VLForConditionalGeneration(
                Qwen2_5_VLConfig.from_dict(config)
            ).save_pretrained(directory)
        loader = ModelLoader(pretrained_model_id=directory, dtype="float32")
        Runtime(
            device="cpu",
            actors={
                "qwen": Qwen25VLEncoder(loader=loader, micro_batch_size=2),
                "longcat": Qwen25VLEncoder(loader=loader, **longcat),
            },
            entry=_Check(),
            batch_wait_seconds=1,
        ).run()
    print("[green]qwen25vl: batched and single encodes agree; template slicing[/green]")
