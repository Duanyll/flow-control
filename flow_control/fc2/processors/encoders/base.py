"""What every prompt encoder exports, and the tokenizer-plus-network case."""

import asyncio
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
from pydantic import PrivateAttr
from torch import Tensor

from flow_control.fc2.models.frozen import FrozenModel
from flow_control.fc2.runtime import Actor, Row, op, rpc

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

    _tokenizer: "PreTrainedTokenizerBase | None" = PrivateAttr(default=None)

    @property
    def tokenizer(self) -> "PreTrainedTokenizerBase":
        if self._tokenizer is None:
            raise RuntimeError(f"{self.name} tokenizer is not loaded")
        return self._tokenizer

    def close(self) -> None:
        self._tokenizer = None
        super().close()

    @abstractmethod
    def tokenize(self, prompt: str) -> Row:
        """Worker thread. The network inputs of one prompt as `[1, L]` host
        tensors, `input_ids` among them."""

    @abstractmethod
    def embeddings(self, inputs: Row) -> list[Row]:
        """Device thread. The inputs of B prompts, concatenated to `[B, L]`, to
        the fields each prompt returns, `[1, ...]` tensors."""

    async def conditions(
        self, prompt: str, images: tuple[Tensor, ...], system_prompt: str | None
    ) -> Row:
        inputs = await asyncio.to_thread(self.tokenize, prompt)
        return await self._encode(inputs["input_ids"].shape[1], inputs.to(self.device))

    @op.batch(limit="micro_batch_size")
    @torch.no_grad()
    def _encode(self, length: int, inputs: list[Row]) -> list[Row]:
        # No inference_mode here. SFT backward can save these inputs for gradients.
        return self.embeddings(
            Row({key: torch.cat([x[key] for x in inputs]) for key in inputs[0]})
        )
