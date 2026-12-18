"""A prompt-aware scalar reward using an OpenAI-compatible vision model."""

import asyncio
import base64
import io
import math
from typing import Literal

from torch import Tensor

from flow_control.fc2.llm import ChatOptions, LLMClient
from flow_control.fc2.runtime import ActorName, Row, host
from flow_control.utils.tensor import tensor_to_pil

from .base import BaseScorer, scorer_registry


def _png_url(image: Tensor) -> str:
    buffer = io.BytesIO()
    tensor_to_pil(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )


@scorer_registry.register("vision")
class VisionScorer(BaseScorer):
    llm: ActorName[LLMClient]
    type: Literal["vision"] = "vision"
    instruction: str = (
        "Rate how closely the image matches the description. "
        "Return a single number from 0 to 1 and no other text."
    )
    options: ChatOptions = ChatOptions(max_tokens=32, temperature=0)

    async def score(self, row: Row) -> float:
        url = await asyncio.to_thread(_png_url, await host(row["clean_image"]))
        result = await self.llm.get().chat_completion(
            [
                {"role": "system", "content": self.instruction},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": url}},
                        {"type": "text", "text": row["prompt"]},
                    ],
                },
            ],
            self.options,
        )
        text = result["choices"][0]["message"]["content"]
        try:
            score = float(text)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Expected a numeric vision score, got {text!r}"
            ) from error
        if not math.isfinite(score):
            raise ValueError(f"Non-finite vision score {score}")
        return score
