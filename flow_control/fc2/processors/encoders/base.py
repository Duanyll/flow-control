"""What every prompt encoder exports, and the tokenizer-plus-network case."""

import asyncio
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

import torch
from pydantic import PositiveInt, PrivateAttr
from torch import Tensor

from flow_control.fc2.models.frozen import FrozenModel
from flow_control.fc2.runtime import Actor, Row, op, rpc, upload

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


class Encoder(Actor, ABC):
    """Turn a prompt, and for a multimodal encoder its images, into condition fields."""

    @rpc
    async def encode(
        self,
        prompt: str,
        images: tuple[Tensor, ...] = (),
        system_prompt: str | None = None,
    ) -> Row:
        """Named fields for one prompt, such as `prompt_embeds` and its mask.

        Each tensor has a leading batch dimension of one. Images are
        `[1, C, H, W]` in `[0, 1]`. An encoder that reads text only ignores them.
        """
        return await self.conditions(prompt, images, system_prompt)

    @abstractmethod
    async def conditions(
        self, prompt: str, images: tuple[Tensor, ...], system_prompt: str | None
    ) -> Row:
        """Runs where the actor is awake. Tokenize off the loop, then await device methods."""


class TextEncoder(FrozenModel, Encoder):
    """A tokenizer and a text network. Prompts of equal token length share a forward."""

    tokenizer_subfolder: str
    max_length: PositiveInt | None = None
    output: ClassVar[str]
    """The field this encoder returns."""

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

    async def conditions(
        self, prompt: str, images: tuple[Tensor, ...], system_prompt: str | None
    ) -> Row:
        ids = await asyncio.to_thread(self.tokenize, prompt)
        embeddings = await self._encode(ids.shape[1], upload(ids, self.device))
        return Row({self.output: embeddings})

    @abstractmethod
    def embeddings(self, input_ids: Tensor) -> Tensor: ...

    @op.batch(limit="micro_batch_size")
    @torch.no_grad()
    def _encode(self, length: int, ids: list[Tensor]) -> list[Tensor]:
        # No inference_mode here. SFT backward can save these inputs for gradients.
        return list(self.embeddings(torch.cat(ids)).split(1))
