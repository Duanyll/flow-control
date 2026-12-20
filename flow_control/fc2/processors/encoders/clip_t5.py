"""T5 sequence embeddings and CLIP pooled embeddings, as FLUX.1 uses them."""

from typing import ClassVar, Literal

from pydantic import PositiveInt
from torch import Tensor

from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import actor_registry

from .base import TextEncoder

FLUX1 = "black-forest-labs/FLUX.1-dev"


@actor_registry.register("t5")
class T5TextEncoder(TextEncoder):
    type: Literal["t5"] = "t5"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id=FLUX1, subfolder="text_encoder_2"
    )
    tokenizer_subfolder: str = "tokenizer_2"
    output: ClassVar[str] = "prompt_embeds"

    def load(self) -> None:
        from transformers import T5EncoderModel, T5Tokenizer

        self._tokenizer = self.loader.companion(T5Tokenizer, self.tokenizer_subfolder)
        model = self.loader.build(T5EncoderModel)
        # Preserve the eager bf16 attention math of existing FC1 caches.
        model.set_attn_implementation("eager")
        self.install(model)

    def embeddings(self, input_ids: Tensor) -> Tensor:
        return self.model(input_ids, output_hidden_states=False)[0]


@actor_registry.register("clip")
class CLIPTextEncoder(TextEncoder):
    type: Literal["clip"] = "clip"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id=FLUX1, subfolder="text_encoder"
    )
    tokenizer_subfolder: str = "tokenizer"
    max_length: PositiveInt | None = 77
    output: ClassVar[str] = "pooled_prompt_embeds"

    def load(self) -> None:
        from transformers import CLIPTextModel, CLIPTokenizer

        self._tokenizer = self.loader.companion(CLIPTokenizer, self.tokenizer_subfolder)
        self.install(self.loader.build(CLIPTextModel))

    def embeddings(self, input_ids: Tensor) -> Tensor:
        return self.model(input_ids, output_hidden_states=False).pooler_output
