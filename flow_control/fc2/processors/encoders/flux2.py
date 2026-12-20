"""FLUX.2-dev's prompt encoder: hidden states of Mistral Small 3.1 over its chat template."""

import asyncio
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
from pydantic import PositiveInt, PrivateAttr
from torch import Tensor

from flow_control.fc2.models.frozen import FrozenModel
from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import Row, actor_registry, host, op
from flow_control.utils.tensor import remove_alpha_channel, tensor_to_pil

from .base import Encoder

if TYPE_CHECKING:
    from transformers import Mistral3ForConditionalGeneration, PixtralProcessor


@actor_registry.register("mistral3")
class Mistral3Encoder(FrozenModel, Encoder):
    """A system turn with the system prompt and a user turn with the prompt,
    padded to `max_sequence_length`. Every position is returned, so text-only
    prompts share a forward."""

    type: Literal["mistral3"] = "mistral3"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="black-forest-labs/FLUX.2-dev", subfolder="text_encoder"
    )
    tokenizer_subfolder: str = "tokenizer"
    """The Pixtral processor of the loader's repository: tokenizer, chat
    template and image processor."""

    encode_with_images: bool = False
    """Show the network the images in the user turn, before the prompt. The
    FLUX.2 pipelines encode the text alone. The images' tokens count against
    `max_sequence_length`."""
    max_sequence_length: PositiveInt = 512
    hidden_state_layers: tuple[int, ...] = (10, 20, 30)
    """Indices into the hidden states (0 is the token embedding), concatenated
    along the feature dimension."""

    _processor: "PixtralProcessor | None" = PrivateAttr(default=None)

    @property
    def processor(self) -> "PixtralProcessor":
        if self._processor is None:
            raise RuntimeError(f"{self.name} processor is not loaded")
        return self._processor

    def load(self) -> None:
        from transformers import Mistral3ForConditionalGeneration, PixtralProcessor

        self._processor = self.loader.companion(
            PixtralProcessor, self.tokenizer_subfolder
        )
        self.install(self.loader.build(Mistral3ForConditionalGeneration))

    def close(self) -> None:
        self._processor = None
        super().close()

    async def conditions(
        self, prompt: str, images: tuple[Tensor, ...], system_prompt: str | None
    ) -> Row:
        pictures = [await host(image) for image in images if self.encode_with_images]
        inputs = await asyncio.to_thread(self.tokenize, prompt, pictures, system_prompt)
        pixels = inputs.get("pixel_values")
        # Prompts of one length whose images were padded alike share a forward.
        mode = (
            inputs["input_ids"].shape[1],
            None if pixels is None else tuple(pixels.shape[1:]),
        )
        return Row(prompt_embeds=await self._encode(mode, inputs.to(self.device)))

    def tokenize(
        self, prompt: str, images: list[Tensor], system_prompt: str | None
    ) -> Row:
        """Worker thread. The network inputs of one prompt as host tensors,
        with `pixel_values` and `image_sizes` when there are images."""
        # The Pixtral image processor rescales by 1/255, so it gets the 8-bit
        # PIL images the FLUX.2 pipeline passes.
        pictures = [
            {"type": "image", "image": tensor_to_pil(remove_alpha_channel(image))}
            for image in images
        ]
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt or ""}]},
            # An [IMG] in the text would break the processor's count of image
            # tokens after truncation.
            {
                "role": "user",
                "content": [*pictures, {"type": "text", "text": prompt.replace("[IMG]", "")}],
            },
        ]  # fmt: skip
        # The Pixtral processor types its chat template for strings.
        inputs = cast(Any, self.processor).apply_chat_template(
            [messages],
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={
                "padding": "max_length",
                "truncation": True,
                "max_length": self.max_sequence_length,
                # Images of several sizes share one tensor; `image_sizes`
                # keeps each one's own.
                "do_pad": True,
            },
        )
        return Row(
            {
                key: inputs[key]
                for key in (
                    "input_ids",
                    "attention_mask",
                    "pixel_values",
                    "image_sizes",
                )
                if key in inputs
            }
        )

    @op.batch(limit="micro_batch_size")
    @torch.no_grad()
    def _encode(
        self, mode: tuple[int, tuple[int, ...] | None], inputs: list[Row]
    ) -> list[Tensor]:
        # No inference_mode here. SFT backward can save these inputs for gradients.
        batch = {key: torch.cat([x[key] for x in inputs]) for key in inputs[0]}
        if "pixel_values" in batch:
            batch["pixel_values"] = batch["pixel_values"].to(self.loader.dtype)
        # The language model and its vision tower; the hidden states need no logits.
        network = cast("Mistral3ForConditionalGeneration", self.model).model
        states = network(
            **batch, output_hidden_states=True, use_cache=False
        ).hidden_states
        embeds = torch.cat([states[i] for i in self.hidden_state_layers], dim=2)
        return list(embeds.split(1))


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    from rich import print
    from transformers import (
        Mistral3Config,
        Mistral3ForConditionalGeneration,
        PixtralProcessor,
    )

    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    prompts = ["a cat", "a dog riding a skateboard down a [IMG]hill"]

    class _Check(Entry):
        text: ActorName[Mistral3Encoder] = Binding("text", Mistral3Encoder)
        seeing: ActorName[Mistral3Encoder] = Binding("seeing", Mistral3Encoder)

        async def main(self) -> None:
            text, seeing = self.text.get(), self.seeing.get()
            sizes = []
            text.model.get_submodule("model").register_forward_pre_hook(
                lambda module, args, kwargs: sizes.append(len(kwargs["input_ids"])),
                with_kwargs=True,
            )
            rng = torch.Generator().manual_seed(0)
            a, b = torch.rand(1, 3, 40, 60, generator=rng), torch.rand(1, 4, 50, 30, generator=rng)  # fmt: skip
            # Both prompts pad to one length and share a forward; images are ignored.
            together = await asyncio.gather(
                *(text.encode(p, (a,), "be brief") for p in prompts)
            )
            assert sizes == [2], sizes
            for prompt, row in zip(prompts, together, strict=True):
                alone = (await text.encode(prompt, (), "be brief"))["prompt_embeds"]
                torch.testing.assert_close(row["prompt_embeds"], alone)
                # Three layers side by side, every padded position kept.
                assert alone.shape == (1, 64, 3 * 32), alone.shape
            other = (await text.encode(prompts[0], (), "say more"))["prompt_embeds"]
            assert not torch.allclose(other, together[0]["prompt_embeds"])
            # With images, the network sees them: their order matters, and two
            # prompts with images of one padded shape share a forward.
            seen = await asyncio.gather(
                seeing.encode(prompts[0], (a, b)), seeing.encode(prompts[1], (a, b))
            )
            alone = (await seeing.encode(prompts[0], (a, b)))["prompt_embeds"]
            torch.testing.assert_close(seen[0]["prompt_embeds"], alone)
            swapped = (await seeing.encode(prompts[0], (b, a)))["prompt_embeds"]
            assert not torch.allclose(swapped, alone)
            plain = (await seeing.encode(prompts[0]))["prompt_embeds"]
            assert plain.shape == alone.shape and not torch.allclose(plain, alone)

    # A tiny Mistral3 from FLUX.2-dev's configuration, beside its real processor.
    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        repo = "black-forest-labs/FLUX.2-dev"
        config = Mistral3Config.from_pretrained(
            repo, subfolder="text_encoder"
        ).to_dict()
        config["text_config"] |= {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
        }
        config["vision_config"] |= {
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "head_dim": 8,
        }
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            Mistral3ForConditionalGeneration(
                Mistral3Config.from_dict(config)
            ).save_pretrained(f"{directory}/text_encoder")
        PixtralProcessor.from_pretrained(repo, subfolder="tokenizer").save_pretrained(
            f"{directory}/tokenizer"
        )
        loader = ModelLoader(
            pretrained_model_id=directory, subfolder="text_encoder", dtype="float32"
        )

        def encoder(**fields: Any) -> Mistral3Encoder:
            return Mistral3Encoder(
                loader=loader,
                micro_batch_size=2,
                max_sequence_length=64,
                hidden_state_layers=(1, 2, 3),
                **fields,
            )

        Runtime(
            device="cpu",
            actors={
                "text": encoder(),
                "seeing": encoder(encode_with_images=True),
            },
            entry=_Check(),
            batch_wait_seconds=1,
        ).run()
    print(
        "[green]mistral3: batched and single encodes agree; images seen on request[/green]"
    )
