"""Prompt-aware rewards and pairwise preferences using an OpenAI-compatible vision model."""

import math
from typing import Literal

from flow_control.fc2.llm import ChatOptions, LLMClient
from flow_control.fc2.llm.messages import messages, reply
from flow_control.fc2.runtime import ActorName, Config, Row

from ..base import BaseJudge, BaseScorer, judge_registry, scorer_registry


class _Vision(Config):
    llm: ActorName[LLMClient]
    type: Literal["vision"] = "vision"
    options: ChatOptions = ChatOptions(max_tokens=32, temperature=0)

    instruction: str

    async def ask(self, prompt: str, *urls: str) -> float:
        result = await self.llm.get().chat_completion(
            messages(prompt, urls, self.instruction), self.options
        )
        text = reply(result)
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
        url = await self.llm.get().image_url(row["clean_image"])
        return await self.ask(row["prompt"], url)


@judge_registry.register("vision")
class VisionJudge(_Vision, BaseJudge):
    instruction: str = (
        "Which image better matches the description? "
        "Return only 1 for the first image, 0 for the second, or 0.5 for a tie."
    )

    async def prepare(self, row: Row) -> Row:
        url = await self.llm.get().image_url(row["clean_image"])
        return Row(prompt=row["prompt"], image_url=url)

    async def judge(self, a: Row, b: Row) -> float:
        async def url(row: Row) -> str:
            if "image_url" in row:
                return row["image_url"]
            return await self.llm.get().image_url(row["clean_image"])

        result = await self.ask(a["prompt"], await url(a), await url(b))
        if not 0 <= result <= 1:
            raise ValueError(f"Expected a preference in [0, 1], got {result}")
        return result
