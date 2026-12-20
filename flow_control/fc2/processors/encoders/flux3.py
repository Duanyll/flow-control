"""FLUX 3 Image Klein's text encoder: the official `text_encoder.py` recipe on Qwen3-VL."""

import math
from typing import TYPE_CHECKING, Literal, cast

import torch
from pydantic import PositiveInt, PrivateAttr
from torch.nn import functional as F

from flow_control.fc2.models.arch.flux3 import FLUX3_DISTILLED
from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import Row, actor_registry

from .base import TextEncoder

if TYPE_CHECKING:
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor


@actor_registry.register("flux3_encoder")
class Flux3Encoder(TextEncoder):
    """Qwen3-VL-4B-Instruct over the plain user-turn chat template. Eight hidden
    layers are concatenated per token into `[1, L, 20480]`, `L` right-padded to a
    multiple of `pad_multiple`. Inside Qwen3-VL the padding is masked and sits
    at position 1, as in training; the output keeps it without a mask, because
    the DiT attends to it. Text only: images are ignored."""

    type: Literal["flux3_encoder"] = "flux3_encoder"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id=FLUX3_DISTILLED, subfolder="text_encoder"
    )
    tokenizer_subfolder: str = "text_encoder"
    """Where the `Qwen3VLProcessor` is, whose chat template formats the prompt."""

    max_sequence_length: PositiveInt = 4096
    pad_multiple: PositiveInt = 80
    hidden_state_layers: tuple[int, ...] = (4, 8, 12, 16, 20, 24, 28, 32)
    """Indices into the hidden states (0 is the token embedding)."""

    _processor: "Qwen3VLProcessor | None" = PrivateAttr(default=None)

    def load(self) -> None:
        from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

        self._processor = self.loader.companion(
            Qwen3VLProcessor, self.tokenizer_subfolder
        )
        self._tokenizer = self._processor.tokenizer
        self.install(self.loader.build(Qwen3VLForConditionalGeneration))

    def close(self) -> None:
        self._processor = None
        super().close()

    def tokenize(self, prompt: str) -> Row:
        if self._processor is None:
            raise RuntimeError(f"{self.name} processor is not loaded")
        text = self._processor.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        # One tokenizer setting for every call: concurrent calls share the
        # tokenizer. Padding to the multiple is appended here.
        ids = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_sequence_length,
        )["input_ids"]
        real = ids.shape[1]
        length = min(
            math.ceil(real / self.pad_multiple) * self.pad_multiple,
            self.max_sequence_length,
        )
        pad = cast(int, self.tokenizer.pad_token_id)
        positions = torch.arange(length)[None]
        mask = positions < real
        return Row(
            input_ids=F.pad(ids, (0, length - real), value=pad),
            attention_mask=mask.long(),
            position_ids=positions.masked_fill(~mask, 1),
        )

    def embeddings(self, inputs: Row) -> list[Row]:
        # The decoder alone: the hidden states need no logits.
        network = cast("Qwen3VLForConditionalGeneration", self.model).model
        states = network(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            # Text, then the three multimodal RoPE axes: all the text position.
            position_ids=inputs["position_ids"][None].expand(4, -1, -1),
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states
        embeds = torch.cat([states[i] for i in self.hidden_state_layers], dim=-1)
        return [Row(prompt_embeds=x) for x in embeds.split(1)]


if __name__ == "__main__":
    import asyncio
    from tempfile import TemporaryDirectory

    from rich import print
    from transformers import (
        Qwen3VLConfig,
        Qwen3VLForConditionalGeneration,
        Qwen3VLProcessor,
    )

    from flow_control.fc2.runtime import ActorName, Binding, Entry, Runtime

    short, long = "a cat", "a dog riding a skateboard " * 20

    class _Check(Entry):
        encoder: ActorName[Flux3Encoder] = Binding("encoder", Flux3Encoder)

        async def main(self) -> None:
            encoder = self.encoder.get()
            sizes = []
            encoder.model.get_submodule("model").register_forward_pre_hook(
                lambda module, args, kwargs: sizes.append(len(kwargs["input_ids"])),
                with_kwargs=True,
            )
            inputs = encoder.tokenize(short)
            # Right-padded to 80, the padding at position 1.
            assert inputs["input_ids"].shape == (1, 80)
            real = int(inputs["attention_mask"].sum())
            assert inputs["position_ids"][0, :real].tolist() == list(range(real))
            assert (inputs["position_ids"][0, real:] == 1).all()
            # Prompts of one padded length share a forward.
            prompts = [short, "a red fox", long]
            together = await asyncio.gather(*map(encoder.encode, prompts))
            assert sizes == [2, 1], sizes
            for prompt, row in zip(prompts, together, strict=True):
                alone = (await encoder.encode(prompt))["prompt_embeds"]
                torch.testing.assert_close(row["prompt_embeds"], alone)
            # Eight layers side by side; the long prompt pads to 160.
            assert together[0]["prompt_embeds"].shape == (1, 80, 8 * 16)
            assert together[2]["prompt_embeds"].shape == (1, 160, 8 * 16)

    # A tiny Qwen3-VL beside the real processor.
    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        config = Qwen3VLConfig.from_pretrained(
            FLUX3_DISTILLED, subfolder="text_encoder"
        ).to_dict()
        config["text_config"] |= {
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 33,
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
            Qwen3VLForConditionalGeneration(
                Qwen3VLConfig.from_dict(config)
            ).save_pretrained(directory)
        Qwen3VLProcessor.from_pretrained(
            FLUX3_DISTILLED, subfolder="text_encoder"
        ).save_pretrained(directory)
        Runtime(
            device="cpu",
            actors={
                "encoder": Flux3Encoder(
                    loader=ModelLoader(pretrained_model_id=directory, dtype="float32"),
                    tokenizer_subfolder="",
                    micro_batch_size=2,
                )
            },
            entry=_Check(),
            batch_wait_seconds=1,
        ).run()
    print("[green]flux3_encoder: padding to 80, positions, batched encodes ok[/green]")
