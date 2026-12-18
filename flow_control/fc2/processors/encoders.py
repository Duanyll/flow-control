"""Frozen FLUX.1 encoders. Each actor owns its own local network."""

import asyncio
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Literal, cast

import torch
from pydantic import PositiveInt, PrivateAttr
from torch import Tensor, nn

from flow_control.fc2.models.loader import ModelLoader
from flow_control.fc2.runtime import Actor, actor_registry, op, rpc, upload
from flow_control.utils.tensor import remove_alpha_channel

if TYPE_CHECKING:
    from diffusers import AutoencoderKL
    from transformers import PreTrainedTokenizerBase


FLUX1 = "black-forest-labs/FLUX.1-dev"


class FrozenEncoder(Actor, ABC):
    loader: ModelLoader
    micro_batch_size: PositiveInt = 1

    _model: nn.Module | None = PrivateAttr(default=None)

    @property
    def model(self) -> nn.Module:
        if self._model is None:
            raise RuntimeError(f"{self.name} is not loaded")
        return self._model

    @abstractmethod
    def load(self) -> None: ...

    def install(self, network: nn.Module) -> None:
        self._model = network.eval().requires_grad_(False)

    def sleep(self) -> None:
        self.model.to("cpu")

    def wake(self, use: str) -> None:
        self.model.to(self.device)

    def close(self) -> None:
        self._model = None


class TextEncoder(FrozenEncoder):
    tokenizer_subfolder: str
    max_length: PositiveInt | None = None
    _tokenizer: "PreTrainedTokenizerBase | None" = PrivateAttr(default=None)

    def close(self) -> None:
        self._tokenizer = None
        super().close()

    def tokenize(self, prompt: str) -> Tensor:
        if self._tokenizer is None:
            raise RuntimeError(f"{self.name} tokenizer is not loaded")
        return self._tokenizer(
            [prompt],
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids

    @rpc
    async def encode(self, prompt: str) -> Tensor:
        ids = await asyncio.to_thread(self.tokenize, prompt)
        return await self._encode(ids.shape[1], upload(ids, self.device))

    @abstractmethod
    def embeddings(self, input_ids: Tensor) -> Tensor: ...

    @op.batch(limit="micro_batch_size")
    @torch.no_grad()
    def _encode(self, length: int, ids: list[Tensor]) -> list[Tensor]:
        # No inference_mode here. SFT backward can save these inputs for gradients.
        return list(self.embeddings(torch.cat(ids)).split(1))


@actor_registry.register("t5")
class T5TextEncoder(TextEncoder):
    type: Literal["t5"] = "t5"
    loader: ModelLoader = ModelLoader(
        pretrained_model_id=FLUX1, subfolder="text_encoder_2"
    )
    tokenizer_subfolder: str = "tokenizer_2"

    def load(self) -> None:
        from transformers import T5EncoderModel, T5Tokenizer

        self._tokenizer = T5Tokenizer.from_pretrained(
            self.loader.pretrained_model_id,
            subfolder=self.tokenizer_subfolder,
            revision=self.loader.revision,
        )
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

    def load(self) -> None:
        from transformers import CLIPTextModel, CLIPTokenizer

        self._tokenizer = CLIPTokenizer.from_pretrained(
            self.loader.pretrained_model_id,
            subfolder=self.tokenizer_subfolder,
            revision=self.loader.revision,
        )
        self.install(self.loader.build(CLIPTextModel))

    def embeddings(self, input_ids: Tensor) -> Tensor:
        return self.model(input_ids, output_hidden_states=False).pooler_output


@actor_registry.register("flux1_vae")
class Flux1VAE(FrozenEncoder):
    type: Literal["flux1_vae"] = "flux1_vae"
    loader: ModelLoader = ModelLoader(pretrained_model_id=FLUX1, subfolder="vae")

    def load(self) -> None:
        from diffusers import AutoencoderKL

        self.install(self.loader.build(AutoencoderKL))

    @rpc
    async def encode(self, image: Tensor) -> Tensor:
        return await self._encode(tuple(image.shape[1:]), image)

    @op.batch(limit="micro_batch_size")
    @torch.no_grad()
    def _encode(self, shape: tuple[int, ...], images: list[Tensor]) -> list[Tensor]:
        model = cast("AutoencoderKL", self.model)
        rgb = torch.cat([remove_alpha_channel(x) for x in images])
        pixels = (2 * rgb - 1).to(self.loader.dtype)
        # FLUX.1 uses the posterior mode even for training.
        x = model.encode(pixels).latent_dist.mode()
        latents = (x - model.config["shift_factor"]) * model.config["scaling_factor"]
        return list(latents.split(1))

    @rpc
    async def decode(self, latent: Tensor) -> Tensor:
        return await self._decode(tuple(latent.shape[1:]), latent)

    @op.batch(limit="micro_batch_size")
    @torch.no_grad()
    def _decode(self, shape: tuple[int, ...], latents: list[Tensor]) -> list[Tensor]:
        model = cast("AutoencoderKL", self.model)
        x = torch.cat(latents).float() / model.config["scaling_factor"]
        x = x + model.config["shift_factor"]
        images = model.decode(x.to(self.loader.dtype), return_dict=False)[0]
        return list((images.float() / 2 + 0.5).clamp(0, 1).split(1))
