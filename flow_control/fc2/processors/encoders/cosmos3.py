"""Cosmos3's prompt ids. The transformer's understanding tower does the encoding."""

import asyncio
from typing import TYPE_CHECKING, Literal, cast

import torch
from pydantic import PrivateAttr
from torch import Tensor

from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import Row, actor_registry

from .base import Encoder

if TYPE_CHECKING:
    from transformers import BatchEncoding, PreTrainedTokenizerFast


@actor_registry.register("cosmos3_encoder")
class Cosmos3Encoder(Encoder):
    """A tokenizer only: `prompt_embeds` is the `[1, L]` int64 ids on the host.

    The ids are those of `Cosmos3OmniPipeline.tokenize_prompt`, except that
    upstream also appends "This image is of HxW resolution." by default. An
    encoder has no row size to fill in, and the JSON-upsampled captions the
    model expects carry a `resolution` field, so the sentence is left out.
    """

    type: Literal["cosmos3_encoder"] = "cosmos3_encoder"
    # The tokenizer-only subfolder has no config.json, which AutoTokenizer
    # looks up first. The fast base class reads tokenizer.json as it is.
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="nvidia/Cosmos3-Nano", subfolder="text_tokenizer"
    )
    default_system_prompt: str = (
        # Upstream's string, typo included: the checkpoints were trained with it.
        "You are a helpful assistant who will generate images from a give prompt."
    )
    use_system_prompt: bool = True
    """Cosmos3-Edge's `model_index.json` sets `default_use_system_prompt` to
    false; Nano and Super default to true."""
    start_of_generation_token: str = "<|vision_start|>"

    _tokenizer: "PreTrainedTokenizerFast | None" = PrivateAttr(default=None)

    @property
    def tokenizer(self) -> "PreTrainedTokenizerFast":
        if self._tokenizer is None:
            raise RuntimeError(f"{self.name} tokenizer is not loaded")
        return self._tokenizer

    def load(self) -> None:
        from transformers import PreTrainedTokenizerFast

        self._tokenizer = self.loader.companion(
            PreTrainedTokenizerFast, self.loader.subfolder
        )

    def close(self) -> None:
        self._tokenizer = None

    async def conditions(
        self, prompt: str, images: tuple[Tensor, ...], system_prompt: str | None
    ) -> Row:
        ids = await asyncio.to_thread(self.tokenize, prompt, system_prompt)
        return Row(prompt_embeds=ids)

    def tokenize(self, prompt: str, system_prompt: str | None) -> Tensor:
        """The chat template, then the end of turn and the start of the image."""
        messages = [{"role": "user", "content": prompt}]
        if self.use_system_prompt:
            system = system_prompt or self.default_system_prompt
            messages.insert(0, {"role": "system", "content": system})
        tokenizer = self.tokenizer
        # return_dict=True always yields a BatchEncoding; the annotation is a
        # union over every combination of tokenize and return_dict.
        encoded = cast(
            "BatchEncoding",
            tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                add_vision_id=False,
                return_dict=True,
            ),
        )
        ids = [
            *encoded["input_ids"],
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids(self.start_of_generation_token),
        ]
        return torch.tensor([ids], dtype=torch.long)


if __name__ == "__main__":
    from rich import print

    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    class _Check(Entry):
        nano: ActorName[Cosmos3Encoder] = Binding("nano", Cosmos3Encoder)
        bare: ActorName[Cosmos3Encoder] = Binding("bare", Cosmos3Encoder)

        async def main(self) -> None:
            nano, bare = self.nano.get(), self.bare.get()

            async def text(actor: Cosmos3Encoder, prompt: str, system: str = "") -> str:
                ids = (await actor.encode(prompt, system_prompt=system))[
                    "prompt_embeds"
                ]
                return str(actor.tokenizer.decode(ids[0].tolist()))

            prompts = ["a cat", "a dog riding a skateboard down a hill"]
            rows = await asyncio.gather(*(nano.encode(p) for p in prompts))
            for prompt, row in zip(prompts, rows, strict=True):
                ids = row["prompt_embeds"]
                assert ids.dtype == torch.long and ids.device.type == "cpu"
                assert torch.equal(ids, (await nano.encode(prompt))["prompt_embeds"])
                decoded = await text(nano, prompt)
                assert decoded.startswith("<|im_start|>system\nYou are a helpful")
                end = "<|im_end|>\n<|im_start|>assistant\n<|im_end|><|vision_start|>"
                assert decoded.endswith(prompt + end), decoded
            # A system prompt replaces the default; without one the user turn starts.
            assert "system\nBe brief.<|im_end|>" in await text(nano, "a", "Be brief.")
            assert (await text(bare, "a cat", "ignored")).startswith("<|im_start|>user")

    Runtime(
        device="cpu",
        actors={
            "nano": Cosmos3Encoder(),
            "bare": Cosmos3Encoder(use_system_prompt=False),
        },
        entry=_Check(),
    ).run()
    print(
        "[green]cosmos3_encoder: chat template, system prompt, ids to the image[/green]"
    )
