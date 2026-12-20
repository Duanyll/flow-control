"""Krea 2's text encoder: twelve Qwen3-VL layers stacked per token, as
`Krea2Pipeline.get_text_hidden_states` computes them."""

from typing import TYPE_CHECKING, Literal, cast

import torch
from pydantic import PositiveInt, PrivateAttr

from flow_control.fc2.models.arch.krea2 import KREA2_RAW
from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import Row, actor_registry

from .base import TextEncoder

if TYPE_CHECKING:
    from transformers import Qwen3VLModel


@actor_registry.register("qwen3vl")
class Qwen3VLEncoder(TextEncoder):
    """The prompt between a fixed describe-the-image system turn and the
    assistant turn, padded in the middle: `[prefix | prompt | padding | suffix]`.
    The padding is masked and takes no position, so the suffix keeps the
    positions it was trained at. Returns `prompt_embeds` `[1, L, 12, hidden]`
    (the layers on their own axis; Krea 2's transformer fuses them) and the
    bool `prompt_embeds_mask` `[1, L]`, both without the prefix,
    `L = max_sequence_length`. Text only: images are ignored."""

    type: Literal["qwen3vl"] = "qwen3vl"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id=KREA2_RAW, subfolder="text_encoder"
    )
    tokenizer_subfolder: str = "tokenizer"

    max_sequence_length: PositiveInt = 512
    """Tokens returned: the prompt and the suffix, padded or truncated to this."""
    select_layers: tuple[int, ...] = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
    """Indices into the hidden states (0 is the token embedding)."""
    prompt_template_encode_prefix: str = (
        "<|im_start|>system\nDescribe the image by detailing the color, shape, size, "
        "texture, quantity, text, spatial relationships of the objects and background:"
        "<|im_end|>\n<|im_start|>user\n"
    )
    prompt_template_encode_suffix: str = "<|im_end|>\n<|im_start|>assistant\n"
    prompt_template_encode_start_idx: int = 34
    """Tokens of the prefix, dropped from the output."""
    prompt_template_encode_num_suffix_tokens: int = 5
    """Tokens of the suffix, kept within `max_sequence_length`."""

    _suffix: Row | None = PrivateAttr(default=None)

    def load(self) -> None:
        from transformers import Qwen2Tokenizer, Qwen3VLModel

        tokenizer = self.loader.companion(Qwen2Tokenizer, self.tokenizer_subfolder)
        # The suffix is the same for every prompt. Tokenized once here, every
        # later call uses one tokenizer setting, so concurrent prompts cannot
        # change each other's padding.
        suffix = tokenizer([self.prompt_template_encode_suffix], return_tensors="pt")
        self._suffix = Row(
            input_ids=suffix.input_ids, attention_mask=suffix.attention_mask
        )
        self._tokenizer = tokenizer
        self.install(self.loader.build(Qwen3VLModel))

    def close(self) -> None:
        self._suffix = None
        super().close()

    def tokenize(self, prompt: str) -> Row:
        if self._suffix is None:
            raise RuntimeError(f"{self.name} tokenizer is not loaded")
        text = self.tokenizer(
            [self.prompt_template_encode_prefix + prompt],
            truncation=True,
            padding="max_length",
            max_length=self.max_sequence_length
            + self.prompt_template_encode_start_idx
            - self.prompt_template_encode_num_suffix_tokens,
            return_tensors="pt",
        )
        return Row(
            {
                key: torch.cat([text[key], self._suffix[key]], dim=1)
                for key in ("input_ids", "attention_mask")
            }
        )

    def embeddings(self, inputs: Row) -> list[Row]:
        mask = inputs["attention_mask"].bool()
        # Count real tokens only; the three multimodal RoPE axes of text are equal.
        positions = (mask.long().cumsum(dim=-1) - 1).clamp(min=0)
        states = cast("Qwen3VLModel", self.model)(
            input_ids=inputs["input_ids"],
            attention_mask=mask,
            position_ids=positions[None].expand(3, -1, -1),
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states
        embeds = torch.stack([states[i] for i in self.select_layers], dim=2)
        start = self.prompt_template_encode_start_idx
        return [
            Row(prompt_embeds=x[None], prompt_embeds_mask=m[None])
            for x, m in zip(embeds[:, start:], mask[:, start:], strict=True)
        ]


if __name__ == "__main__":
    import asyncio
    from tempfile import TemporaryDirectory

    from rich import print
    from transformers import Qwen2Tokenizer, Qwen3VLConfig, Qwen3VLModel

    from flow_control.fc2.models.arch.krea2 import KREA2_TURBO
    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    short, long = "a cat", "a dog riding a skateboard " * 20

    class _Check(Entry):
        encoder: ActorName[Qwen3VLEncoder] = Binding("encoder", Qwen3VLEncoder)

        async def main(self) -> None:
            encoder = self.encoder.get()
            calls: list[dict] = []
            encoder.model.register_forward_pre_hook(
                lambda module, args, kwargs: calls.append(kwargs), with_kwargs=True
            )
            # [prefix 34 | prompt | padding | suffix 5], 64 + 34 tokens in all.
            inputs = encoder.tokenize(short)
            mask = inputs["attention_mask"][0].bool()
            assert inputs["input_ids"].shape == (1, 98) and mask[-5:].all()
            real = int(mask.sum())
            assert mask[: real - 5].all() and not mask[real - 5 : -5].any()
            prompts = [short, "a red fox", long]
            together = await asyncio.gather(*map(encoder.encode, prompts))
            # Every prompt pads to one length: one forward.
            assert [len(call["input_ids"]) for call in calls] == [3], calls
            # The suffix sits right after each prompt's last position. Prompts
            # are tokenized on worker threads, so rows arrive in any order.
            positions = calls[0]["position_ids"]
            assert positions.shape == (3, 3, 98)
            counts = [int(m.sum()) for m in calls[0]["attention_mask"]]
            assert min(counts) == real < max(counts) == 98, counts
            for k, n in enumerate(counts):
                assert positions[0, k, -5:].tolist() == list(range(n - 5, n))
            for prompt, row in zip(prompts, together, strict=True):
                alone = await encoder.encode(prompt)
                for key in ("prompt_embeds", "prompt_embeds_mask"):
                    torch.testing.assert_close(row[key], alone[key])
            # The prefix is dropped; twelve layers on their own axis.
            first = together[0]
            assert first["prompt_embeds"].shape == (1, 64, 12, 16)
            assert first["prompt_embeds_mask"].dtype == torch.bool
            assert int(first["prompt_embeds_mask"].sum()) == real - 34
            # The long prompt is truncated before the suffix.
            assert together[2]["prompt_embeds_mask"].all()

    # A tiny Qwen3-VL beside the real tokenizer (Turbo's cache is complete).
    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        config = Qwen3VLConfig.from_pretrained(
            KREA2_TURBO, subfolder="text_encoder"
        ).to_dict()
        config["text_config"] |= {
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 36,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
        }
        config["text_config"]["rope_parameters"]["mrope_section"] = [2, 1, 1]
        config["vision_config"] |= {
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "out_hidden_size": 16,
            "deepstack_visual_indexes": [0],
        }
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            Qwen3VLModel(Qwen3VLConfig.from_dict(config)).save_pretrained(
                f"{directory}/text_encoder"
            )
        Qwen2Tokenizer.from_pretrained(
            KREA2_TURBO, subfolder="tokenizer"
        ).save_pretrained(f"{directory}/tokenizer")
        Runtime(
            device="cpu",
            actors={
                "encoder": Qwen3VLEncoder(
                    loader=ModelLoader(
                        pretrained_model_id=directory,
                        subfolder="text_encoder",
                        dtype="float32",
                    ),
                    max_sequence_length=64,
                    micro_batch_size=3,
                )
            },
            entry=_Check(),
            batch_wait_seconds=1,
        ).run()
    print("[green]qwen3vl: mid-template padding, positions, batched encodes ok[/green]")
