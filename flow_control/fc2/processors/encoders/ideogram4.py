"""Ideogram 4's text features: 13 tapped Qwen3-VL-8B decoder layers, interleaved."""

from collections.abc import Iterator
from typing import TYPE_CHECKING, Literal, cast

import torch
from einops import rearrange
from pydantic import PositiveInt
from torch import Tensor

from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import Row, actor_registry

from .base import TextEncoder

if TYPE_CHECKING:
    from transformers import Qwen3VLTextModel

IDEOGRAM4_REPO = "ideogram-ai/ideogram-4-fp8"


def language_model(key: str, tensor: Tensor) -> Iterator[tuple[str, Tensor]]:
    """The release stores the whole Qwen3-VL; only its language model is built."""
    if key.startswith("language_model."):
        yield key.removeprefix("language_model."), tensor


@actor_registry.register("ideogram4_encoder")
class Ideogram4Encoder(TextEncoder):
    """`prompt_embeds` `[1, L, 13 * hidden]`, `(hidden, layer)` interleaved.

    Replicates the official `_encode_text`: the bare chat template (no system
    prompt), the decoder layers driven by hand so the last tap is taken before
    the final norm. The official encoder also sees the packed image slots
    after the text, masked out; the encoder is causal, so the text features
    are the same without them. The release stores the encoder weight-only fp8.
    """

    type: Literal["ideogram4_encoder"] = "ideogram4_encoder"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id=IDEOGRAM4_REPO, subfolder="text_encoder"
    )
    tokenizer_subfolder: str = "tokenizer"

    max_sequence_length: PositiveInt = 2048
    """A longer prompt is an error; it is never truncated."""
    select_layers: tuple[int, ...] = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)
    """Decoder layers whose outputs are tapped, in this order."""

    def load(self) -> None:
        from transformers import Qwen2Tokenizer, Qwen3VLTextModel

        self._tokenizer = self.loader.companion(
            Qwen2Tokenizer, self.tokenizer_subfolder
        )
        self.install(self.loader.build(Qwen3VLTextModel, convert=language_model))

    def tokenize(self, prompt: str) -> Row:
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )
        ids = self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        ).input_ids
        if ids.shape[1] > self.max_sequence_length:
            raise ValueError(
                f"The prompt has {ids.shape[1]} tokens, above "
                f"max_sequence_length={self.max_sequence_length}."
            )
        return Row(input_ids=ids)

    def embeddings(self, inputs: Row) -> list[Row]:
        from transformers.masking_utils import create_causal_mask

        model = cast("Qwen3VLTextModel", self.model)
        ids = inputs["input_ids"]
        embeds = model.embed_tokens(ids)
        positions = torch.arange(ids.shape[1], device=ids.device).expand_as(ids)
        mask = create_causal_mask(
            config=model.config,
            inputs_embeds=embeds,
            attention_mask=torch.ones_like(ids),
            past_key_values=None,
            position_ids=positions,
        )
        # Text positions are equal on the three mRoPE axes.
        rope = model.rotary_emb(embeds, positions.expand(3, -1, -1))
        taps = []
        hidden = embeds
        for index, layer in enumerate(model.layers):
            hidden = layer(
                hidden,
                attention_mask=mask,
                position_ids=positions,
                past_key_values=None,
                position_embeddings=rope,
            )
            if index in self.select_layers:
                taps.append(hidden)
        embeds = rearrange(torch.stack(taps, dim=-1), "b l h k -> b l (h k)")
        return [Row(prompt_embeds=x) for x in embeds.split(1)]


if __name__ == "__main__":
    import asyncio
    import os
    from tempfile import TemporaryDirectory

    from rich import print
    from safetensors.torch import save_file
    from transformers import (
        Qwen2Tokenizer,
        Qwen3VLConfig,
        Qwen3VLTextConfig,
        Qwen3VLTextModel,
    )

    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    # Two prompts of one length share a forward.
    prompts = ["a cat", "a dog", "a dog riding a skateboard down a hill"]
    taps = (0, 2, 3)

    class _Check(Entry):
        encoder: ActorName[Ideogram4Encoder] = Binding("encoder", Ideogram4Encoder)

        async def main(self) -> None:
            encoder = self.encoder.get()
            model = cast(Qwen3VLTextModel, encoder.model)
            sizes = []
            model.layers[0].register_forward_pre_hook(
                lambda module, args: sizes.append(len(args[0]))
            )
            together = await asyncio.gather(*(encoder.encode(p) for p in prompts))
            assert sorted(sizes) == [1, 2], sizes
            for prompt, row in zip(prompts, together, strict=True):
                alone = (await encoder.encode(prompt))["prompt_embeds"]
                torch.testing.assert_close(row["prompt_embeds"], alone)
                ids = encoder.tokenize(prompt)["input_ids"]
                states = model(input_ids=ids, output_hidden_states=True).hidden_states
                # Layer by layer, interleaved; the last tap precedes the norm.
                assert alone.shape == (1, ids.shape[1], 3 * 32)
                for slot, layer in enumerate(taps[:-1]):
                    assert torch.equal(alone[..., slot::3], states[layer + 1])
                normed = model(input_ids=ids).last_hidden_state
                assert not torch.equal(alone[..., 2::3], normed)
                torch.testing.assert_close(model.norm(alone[..., 2::3]), normed)
            try:
                await encoder.encode("word " * 40)
            except ValueError as error:
                assert "max_sequence_length=32" in str(error), error
            else:
                raise AssertionError("a prompt past max_sequence_length must fail")

    # A tiny Qwen3-VL language model in the release's fp8 layout, beside the
    # release's tokenizer.
    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        config = Qwen3VLConfig.from_pretrained(IDEOGRAM4_REPO, subfolder="text_encoder")
        settings = config.to_dict()
        settings["text_config"] |= {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
        }
        settings["text_config"]["rope_parameters"]["mrope_section"] = [2, 1, 1]
        config = Qwen3VLConfig.from_dict(settings)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            text = Qwen3VLTextModel(Qwen3VLTextConfig(**settings["text_config"]))
        stored: dict[str, Tensor] = {"visual.unused": torch.zeros(2)}
        for key, value in text.state_dict().items():
            key = f"language_model.{key}"
            if value.ndim == 2 and "embed_tokens" not in key:
                scale = value.abs().amax(dim=1) / 448
                stored[key] = (value / scale[:, None]).to(torch.float8_e4m3fn)
                stored[f"{key}_scale"] = scale
            else:
                stored[key] = value
        os.makedirs(f"{directory}/text_encoder")
        config.save_pretrained(f"{directory}/text_encoder")
        save_file(stored, f"{directory}/text_encoder/model.safetensors")
        Qwen2Tokenizer.from_pretrained(
            IDEOGRAM4_REPO, subfolder="tokenizer"
        ).save_pretrained(f"{directory}/tokenizer")
        loader = ModelLoader(
            pretrained_model_id=directory, subfolder="text_encoder", dtype="float32"
        )
        encoder = Ideogram4Encoder(
            loader=loader,
            select_layers=taps,
            max_sequence_length=32,
            micro_batch_size=3,
        )
        Runtime(
            device="cpu",
            actors={"encoder": encoder},
            entry=_Check(),
            batch_wait_seconds=1,
        ).run()
    print(
        "[green]ideogram4 encoder: fp8 language model, interleaved taps, length limit[/green]"
    )
