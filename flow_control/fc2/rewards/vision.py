"""Prompt-aware rewards and pairwise preferences using an OpenAI-compatible vision model."""

import asyncio
import base64
import io
import math
from typing import Literal

from torch import Tensor

from flow_control.fc2.llm import ChatOptions, LLMClient
from flow_control.fc2.runtime import ActorName, Config, Row, host
from flow_control.utils.tensor import tensor_to_pil

from .base import BaseJudge, BaseScorer, judge_registry, scorer_registry


def _png_url(image: Tensor) -> str:
    buffer = io.BytesIO()
    tensor_to_pil(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )


async def _image_url(row: Row) -> str:
    return await asyncio.to_thread(_png_url, await host(row["clean_image"]))


class _Vision(Config):
    llm: ActorName[LLMClient]
    type: Literal["vision"] = "vision"
    options: ChatOptions = ChatOptions(max_tokens=32, temperature=0)

    instruction: str

    async def ask(self, prompt: str, *urls: str) -> float:
        result = await self.llm.get().chat_completion(
            [
                {"role": "system", "content": self.instruction},
                {
                    "role": "user",
                    "content": [
                        *(
                            {"type": "image_url", "image_url": {"url": url}}
                            for url in urls
                        ),
                        {"type": "text", "text": prompt},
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


@scorer_registry.register("vision")
class VisionScorer(_Vision, BaseScorer):
    instruction: str = (
        "Rate how closely the image matches the description. "
        "Return a single number from 0 to 1 and no other text."
    )

    async def score(self, row: Row) -> float:
        return await self.ask(row["prompt"], await _image_url(row))


@judge_registry.register("vision")
class VisionJudge(_Vision, BaseJudge):
    instruction: str = (
        "Which image better matches the description? "
        "Return only 1 for the first image, 0 for the second, or 0.5 for a tie."
    )

    async def prepare(self, row: Row) -> Row:
        return Row(prompt=row["prompt"], image_url=await _image_url(row))

    async def judge(self, a: Row, b: Row) -> float:
        async def url(row: Row) -> str:
            return row["image_url"] if "image_url" in row else await _image_url(row)

        result = await self.ask(a["prompt"], await url(a), await url(b))
        if not 0 <= result <= 1:
            raise ValueError(f"Expected a preference in [0, 1], got {result}")
        return result
