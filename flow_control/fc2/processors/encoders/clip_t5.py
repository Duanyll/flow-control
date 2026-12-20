"""T5 sequence embeddings and CLIP pooled embeddings, as FLUX.1 uses them."""

from typing import Literal

from pydantic import PositiveInt

from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import Row, actor_registry

from .base import TextEncoder

FLUX1 = "black-forest-labs/FLUX.1-dev"


class PaddedTextEncoder(TextEncoder):
    """Reads the prompt alone, as ids truncated and padded to a fixed length."""

    max_length: PositiveInt | None = None
    """None takes the tokenizer's `model_max_length`."""

    def tokenize(self, prompt: str) -> Row:
        return Row(
            input_ids=self.tokenizer(
                [prompt],
                padding="max_length",
                max_length=self.max_length,
                truncation=True,
                return_tensors="pt",
            ).input_ids
        )


@actor_registry.register("t5")
class T5TextEncoder(PaddedTextEncoder):
    type: Literal["t5"] = "t5"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id=FLUX1, subfolder="text_encoder_2"
    )
    tokenizer_subfolder: str = "tokenizer_2"

    def load(self) -> None:
        from transformers import T5EncoderModel, T5Tokenizer

        self._tokenizer = self.loader.companion(T5Tokenizer, self.tokenizer_subfolder)
        model = self.loader.build(T5EncoderModel)
        # Preserve the eager bf16 attention math of existing FC1 caches.
        model.set_attn_implementation("eager")
        self.install(model)

    def embeddings(self, inputs: Row) -> list[Row]:
        hidden = self.model(inputs["input_ids"], output_hidden_states=False)[0]
        return [Row(prompt_embeds=x) for x in hidden.split(1)]


@actor_registry.register("clip")
class CLIPTextEncoder(PaddedTextEncoder):
    type: Literal["clip"] = "clip"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id=FLUX1, subfolder="text_encoder"
    )
    tokenizer_subfolder: str = "tokenizer"
    max_length: PositiveInt | None = 77

    def load(self) -> None:
        from transformers import CLIPTextModel, CLIPTokenizer

        self._tokenizer = self.loader.companion(CLIPTokenizer, self.tokenizer_subfolder)
        self.install(self.loader.build(CLIPTextModel))

    def embeddings(self, inputs: Row) -> list[Row]:
        pooled = self.model(inputs["input_ids"], output_hidden_states=False)
        return [Row(pooled_prompt_embeds=x) for x in pooled.pooler_output.split(1)]
