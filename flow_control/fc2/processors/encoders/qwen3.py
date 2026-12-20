"""Qwen3 hidden states of a chat-formatted prompt, as Z-Image and FLUX.2 klein read them."""

from typing import TYPE_CHECKING, Literal, cast

import torch
from pydantic import PositiveInt

from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import Row, actor_registry

from .base import TextEncoder

if TYPE_CHECKING:
    from transformers import Qwen3ForCausalLM


@actor_registry.register("qwen3")
class Qwen3Encoder(TextEncoder):
    type: Literal["qwen3"] = "qwen3"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id="Tongyi-MAI/Z-Image", subfolder="text_encoder"
    )
    tokenizer_subfolder: str = "tokenizer"

    max_sequence_length: PositiveInt = 512
    """Tokens after the chat template, truncated and padded to this length."""
    hidden_state_layers: tuple[int, ...] = (-2,)
    """Indices into the hidden states (0 is the token embedding), concatenated
    along the feature dimension."""
    enable_thinking: bool = True
    keep_padding_tokens: bool = False
    """Return all `max_sequence_length` positions instead of the prompt's tokens."""

    def load(self) -> None:
        from transformers import Qwen2Tokenizer, Qwen3ForCausalLM

        self._tokenizer = self.loader.companion(
            Qwen2Tokenizer, self.tokenizer_subfolder
        )
        self.install(self.loader.build(Qwen3ForCausalLM))

    def tokenize(self, prompt: str) -> Row:
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )
        inputs = self.tokenizer(
            [text],
            padding="max_length",
            max_length=self.max_sequence_length,
            truncation=True,
            return_tensors="pt",
        )
        return Row(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask)

    def embeddings(self, inputs: Row) -> list[Row]:
        mask = inputs["attention_mask"].bool()
        # The decoder alone: the hidden states need no logits.
        network = cast("Qwen3ForCausalLM", self.model).model
        states = network(
            input_ids=inputs["input_ids"],
            attention_mask=mask,
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states
        embeds = torch.cat([states[i] for i in self.hidden_state_layers], dim=2)
        if self.keep_padding_tokens:
            return [Row(prompt_embeds=x) for x in embeds.split(1)]
        return [
            Row(prompt_embeds=x[m][None]) for x, m in zip(embeds, mask, strict=True)
        ]


if __name__ == "__main__":
    import asyncio
    from tempfile import TemporaryDirectory

    from rich import print
    from transformers import Qwen2Tokenizer, Qwen3Config, Qwen3ForCausalLM

    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    prompts = ["a cat", "a dog riding a skateboard down a hill"]

    class _Check(Entry):
        trimmed: ActorName[Qwen3Encoder] = Binding("trimmed", Qwen3Encoder)
        padded: ActorName[Qwen3Encoder] = Binding("padded", Qwen3Encoder)

        async def main(self) -> None:
            trimmed, padded = self.trimmed.get(), self.padded.get()
            sizes = []
            trimmed.model.get_submodule("model").register_forward_pre_hook(
                lambda module, args, kwargs: sizes.append(len(kwargs["input_ids"])),
                with_kwargs=True,
            )
            # Both prompts pad to one length and share a forward.
            together = await asyncio.gather(*(trimmed.encode(p) for p in prompts))
            for prompt, row in zip(prompts, together, strict=True):
                alone = (await trimmed.encode(prompt))["prompt_embeds"]
                torch.testing.assert_close(row["prompt_embeds"], alone)
                full = (await padded.encode(prompt))["prompt_embeds"]
                # Two layers side by side, every padded position kept.
                assert full.shape == (1, 64, 64), full.shape
                n = alone.shape[1]
                assert 0 < n < 64
                assert torch.equal(full[:, :n, :32], alone)
            assert sizes == [2, 1, 1], sizes
            lengths = [row["prompt_embeds"].shape[1] for row in together]
            assert lengths[0] < lengths[1], lengths

    # A tiny Qwen3 beside the real Z-Image tokenizer.
    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        config = Qwen3Config(
            vocab_size=151936,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            Qwen3ForCausalLM(config).save_pretrained(f"{directory}/text_encoder")
        Qwen2Tokenizer.from_pretrained(
            "Tongyi-MAI/Z-Image", subfolder="tokenizer"
        ).save_pretrained(f"{directory}/tokenizer")
        loader = ModelLoader(
            pretrained_model_id=directory, subfolder="text_encoder", dtype="float32"
        )
        Runtime(
            device="cpu",
            actors={
                "trimmed": Qwen3Encoder(
                    loader=loader, max_sequence_length=64, micro_batch_size=2
                ),
                "padded": Qwen3Encoder(
                    loader=loader,
                    max_sequence_length=64,
                    hidden_state_layers=(-2, 3),
                    keep_padding_tokens=True,
                ),
            },
            entry=_Check(),
            batch_wait_seconds=1,
        ).run()
    print(
        "[green]qwen3: batched and single encodes agree, padding kept or dropped[/green]"
    )
