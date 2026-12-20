"""UnifiedReward: a vision model behind an `llm` actor rates one image on tagged
1-5 axes (scorer), or compares two images on the official pairwise templates
(judge). Every request carries the system turn "You are a helpful assistant."
and puts the images before the text."""

import re
from typing import Literal

from flow_control.fc2.llm import ChatOptions, LLMClient
from flow_control.fc2.llm.messages import messages, reply
from flow_control.fc2.runtime import ActorName, Config, Row
from flow_control.utils.logging import get_logger

from ..base import BaseJudge, BaseScorer, judge_registry, scorer_registry
from ..normalize import AffineNormalize, Normalize

logger = get_logger(__name__)

SYSTEM_PROMPT = "You are a helpful assistant."

DEFAULT_PROMPT_TEMPLATE = (
    "You are presented with a generated image and its associated text caption. "
    "Your task is to analyze the image across multiple dimensions in relation to the caption. Specifically:\n"
    "Provide overall assessments for the image along the following axes (each rated from 1 to 5):\n"
    "- Alignment Score: How well the image matches the caption in terms of content.\n"
    "- Coherence Score: How logically consistent the image is (absence of visual glitches, object distortions, etc.).\n"
    "- Style Score: How aesthetically appealing the image looks, regardless of caption accuracy.\n\n"
    "Output your evaluation using the format below:\n\n"
    "Alignment Score (1-5): X\n"
    "Coherence Score (1-5): Y\n"
    "Style Score (1-5): Z\n\n"
    "Your task is provided as follows:\n"
    "Text Caption: [{prompt}]"
)

# The official pairwise templates, verbatim.
PAIR_SCORE_TEMPLATE = (  # UnifiedReward-2.0 pair_score_image_generation.py
    "You are presented with two generated images (Image 1 and Image 2) along with a shared text caption. "
    "Your task is to comparatively evaluate the two images across three specific dimensions:\n\n"
    "- Alignment Score: How well each image matches the caption in terms of content.\n"
    "- Coherence Score: How logically consistent and visually coherent each image is (absence of visual glitches, distorted objects, etc.).\n"
    "- Style Score: How aesthetically appealing each image is, regardless of caption accuracy.\n\n"
    "For each dimension, you must assign a relative score to Image 1 and Image 2, such that:\n"
    "- Each score is a float between 0 and 1 (inclusive).\n"
    "- The scores for Image 1 and Image 2 must sum to exactly 1.0 for each dimension.\n"
    "- The higher the score, the better that image is in the corresponding dimension *relative to the other*.\n\n"
    "This format emphasizes comparative quality rather than absolute evaluation.\n\n"
    "Please provide your evaluation in the format below:\n\n"
    "Alignment Score:\n"
    " Image 1: X\n"
    " Image 2: Y\n\n"
    "Coherence Score:\n"
    " Image 1: X\n"
    " Image 2: Y\n\n"
    "Style Score:\n"
    " Image 1: X\n"
    " Image 2: Y\n\n"
    "Your task is provided as follows:\n"
    "Text Caption: [{prompt}]"
)
PAIR_RANK_TEMPLATE = (  # qwen_pair_rank_image_generation.py
    "You are given a text caption and two generated images based on that caption. "
    "Your task is to evaluate and compare these images based on two key criteria:\n"
    "1. Alignment with the Caption: Assess how well each image aligns with the provided caption. "
    "Consider the accuracy of depicted objects, their relationships, and attributes as described in the caption.\n"
    "2. Overall Image Quality: Examine the visual quality of each image, including clarity, detail preservation, "
    "color accuracy, and overall aesthetic appeal.\n"
    "Compare both images using the above criteria and select the one that better aligns with the caption "
    "while exhibiting superior visual quality.\n"
    'Provide a clear conclusion such as "Image 1 is better.", "Image 2 is better." '
    'and "Both images are equally good."\n'
    "Your task is provided as follows:\n"
    "Text Caption: [{prompt}]"
)
PAIR_DIMENSIONS = ("Alignment Score", "Coherence Score", "Style Score")
PAIR_VERDICTS = {
    "image 1 is better": 1.0,
    "image 2 is better": 0.0,
    "both images are equally good": 0.5,
}
_NUMBER = r"\d*\.?\d+"


class ScoreTag(Config):
    """An axis read from the reply as `<name> (1-5): <value>`."""

    name: str
    weight: float = 1.0
    """Component weight before the scorer's own `weight`."""


class _UnifiedReward(Config):
    llm: ActorName[LLMClient]
    type: Literal["unified_reward"] = "unified_reward"
    options: ChatOptions = ChatOptions()
    """Over the actor's options, field by field."""

    async def ask(self, prompt: str, *urls: str) -> str:
        result = await self.llm.get().chat_completion(
            messages(prompt, urls, SYSTEM_PROMPT), self.options
        )
        return reply(result)


@scorer_registry.register("unified_reward")
class UnifiedRewardScorer(_UnifiedReward, BaseScorer):
    """One request per candidate and one component per score tag, labelled by
    the tag's name in snake case. A tag missing from the reply scores 0, with
    a warning."""

    prompt_template: str = DEFAULT_PROMPT_TEMPLATE
    """Formatted with the row's `prompt`."""
    score_tags: tuple[ScoreTag, ...] = (
        ScoreTag(name="Alignment Score"),
        ScoreTag(name="Coherence Score"),
        ScoreTag(name="Style Score"),
    )
    normalize: Normalize | None = AffineNormalize(scale=0.2)
    """Raw scores are in [1, 5]; the default maps them to [0.2, 1]."""

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(tag.name.lower().replace(" ", "_") for tag in self.score_tags)

    @property
    def weights(self) -> tuple[float, ...]:
        return tuple(self.weight * tag.weight for tag in self.score_tags)

    def parse(self, output: str) -> tuple[float, ...]:
        """The value of each tag in `output`, 0 where it is missing."""
        scores: list[float] = []
        for tag in self.score_tags:
            pattern = rf"{re.escape(tag.name)}\s*\(1-5\)\s*:\s*({_NUMBER})"
            match = re.search(pattern, output)
            if match is None:
                logger.warning(
                    "Failed to parse score for tag '%s' from LLM output: %s",
                    tag.name,
                    output[:200],
                )
            scores.append(0.0 if match is None else float(match[1]))
        return tuple(scores)

    async def score(self, row: Row) -> tuple[float, ...]:
        url = await self.llm.get().image_url(row["clean_image"])
        return self.parse(
            await self.ask(self.prompt_template.format(prompt=row["prompt"]), url)
        )


@judge_registry.register("unified_reward")
class UnifiedRewardJudge(_UnifiedReward, BaseJudge):
    """One request per order of a pair, Image 1 being `a`, on the official
    template the checkpoint was trained on (`mode`):

    - `score`: the UnifiedReward-2.0 pair-score template
      (`UnifiedReward-2.0-qwen-*`) asks for relative Alignment, Coherence and
      Style scores summing to 1; P(a over b) is the mean over the three of
      `X / (X + Y)`.
    - `rank`: the classic pair-rank template (`UnifiedReward-qwen-7b`,
      `UnifiedReward-7b-v1.5`); the last of "Image 1 is better.", "Image 2 is
      better." and "Both images are equally good." gives 1, 0 and 0.5.

    An answer that cannot be parsed scores 0.5, with a warning. `prepare`
    encodes each image once for all its games."""

    mode: Literal["score", "rank"] = "score"

    async def prepare(self, row: Row) -> Row:
        url = await self.llm.get().image_url(row["clean_image"])
        return Row(prompt=row["prompt"], image_url=url)

    def parse(self, output: str) -> float | None:
        """P(Image 1 over Image 2) read from `output`, None if it cannot be parsed."""
        if self.mode == "rank":
            verdicts = re.findall("|".join(PAIR_VERDICTS), output, re.IGNORECASE)
            return PAIR_VERDICTS[verdicts[-1].lower()] if verdicts else None
        shares: list[float] = []
        for dimension in PAIR_DIMENSIONS:
            match = re.search(
                rf"{dimension}\W*Image 1\W*({_NUMBER})\W*Image 2\W*({_NUMBER})",
                output,
                re.IGNORECASE,
            )
            if match is None:
                return None
            x, y = float(match[1]), float(match[2])
            shares.append(x / (x + y) if x + y > 0 else 0.5)
        return sum(shares) / len(shares)

    async def judge(self, a: Row, b: Row) -> float:
        async def url(row: Row) -> str:
            if "image_url" in row:
                return row["image_url"]
            return await self.llm.get().image_url(row["clean_image"])

        template = PAIR_SCORE_TEMPLATE if self.mode == "score" else PAIR_RANK_TEMPLATE
        output = await self.ask(
            template.format(prompt=a["prompt"]), await url(a), await url(b)
        )
        preference = self.parse(output)
        if preference is None:
            logger.warning(
                "Failed to parse a UnifiedReward pair %s verdict; scoring the pair "
                "0.5. LLM output: %s",
                self.mode,
                output[:200],
            )
            return 0.5
        return preference


if __name__ == "__main__":
    import asyncio
    import base64
    import io
    from collections.abc import Callable
    from typing import Any

    import torch
    from PIL import Image
    from rich import print

    from flow_control.fc2.rollouts.pairwise import preference, schedule, win_rates
    from flow_control.fc2.runtime import Entry, Runtime
    from flow_control.utils.tensor import pil_to_tensor

    def quality(url: str) -> float:
        """Mean of the image a data URL encodes."""
        png = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
        return float(pil_to_tensor(png).double().mean())

    answer: list[Callable[[list[str]], str]] = []
    sent: list[list[dict[str, Any]]] = []
    encoded: list[float] = []

    class _Canned(LLMClient):
        """Answers `answer[0](image urls)`; records messages and encodings."""

        async def image_url(self, image: torch.Tensor) -> str:
            encoded.append(float(image.mean()))
            return await super().image_url(image)

        async def chat_completion(
            self, messages: list[dict[str, Any]], options: ChatOptions | None = None
        ) -> dict[str, Any]:
            sent.append(messages)
            parts = messages[-1]["content"]
            urls = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
            return {"choices": [{"message": {"content": answer[0](urls)}}]}

    def canned(text: str) -> None:
        answer[:] = [lambda _: text]

    def pair_score_output(share_1: list[float]) -> str:
        return "\n".join(
            f"{d}:\n Image 1: {s}\n Image 2: {1 - s}\n"
            for d, s in zip(PAIR_DIMENSIONS, share_1, strict=True)
        )

    # The example output in the official pair_score_image_generation.py.
    official = """
Alignment Score:
 Image 1: 0.435699999332428
 Image 2: 0.564300000667572

Coherence Score:
 Image 1: 0.4180000126361847
 Image 2: 0.5820000171661377

Style Score:
 Image 1: 0.40790000557899475
 Image 2: 0.5921000242233276
"""
    caption = "a red cube on a wooden table"
    images = [torch.full((1, 3, 32, 32), q) for q in (0.2, 0.6, 0.4, 0.8)]
    rows = [Row(prompt=caption, clean_image=image) for image in images]
    a, b = rows[:2]

    class _Check(Entry):
        async def main(self) -> None:
            llm = UnifiedRewardJudge(llm="llm").llm.get()
            url_a, url_b = (
                await llm.image_url(images[0]),
                await llm.image_url(images[1]),
            )

            # score: the mean over the three dimensions of X / (X + Y), Image 1
            # = a (Style sums to 1.00000003: the raw mean of X would be
            # 0.42053333918). Images go before the text, after the system turn.
            judge = UnifiedRewardJudge(llm="llm")
            canned(official)
            p = await judge.judge(a, b)
            assert abs(p - 0.4205333309779566) < 1e-12, p
            system, user = sent[-1]
            assert system == {"role": "system", "content": SYSTEM_PROMPT}, system
            assert [part["type"] for part in user["content"]] == [
                "image_url",
                "image_url",
                "text",
            ]
            assert user["content"][2]["text"] == PAIR_SCORE_TEMPLATE.format(
                prompt=caption
            )
            assert [part["image_url"]["url"] for part in user["content"][:2]] == [
                url_a,
                url_b,
            ]
            canned(official.replace("Style Score:", "**style score:**"))
            assert await judge.judge(a, b) == p

            # rank: the last conclusion sentence decides, case-insensitively.
            ranked = UnifiedRewardJudge(llm="llm", mode="rank")
            for output, expected in [
                ("Image 1 is better.", 1.0),
                (
                    "Image 1 is better aligned, but its cube is distorted. "
                    "Overall, image 2 is better.",
                    0.0,
                ),
                ("Both images are equally good.", 0.5),
            ]:
                canned(output)
                assert await ranked.judge(a, b) == expected, output
            text = sent[-1][1]["content"][2]["text"]
            assert text == PAIR_RANK_TEMPLATE.format(prompt=caption), text

            # Unparseable: garbage, or a score answer missing a dimension, is a tie.
            for unparsed, output in [
                (ranked, "I cannot tell."),
                (judge, "I cannot tell."),
                (judge, official.split("Coherence")[0]),
            ]:
                canned(output)
                tie = await unparsed.judge(a, b)
                assert tie == 0.5, (unparsed.mode, output, tie)

            # A judge favouring Image 1 by 0.1 on every dimension folds back to
            # q_a / (q_a + q_b) when both orders are asked, (a, b) then (b, a).
            def biased(urls: list[str]) -> str:
                q_1, q_2 = map(quality, urls)
                return pair_score_output([q_1 / (q_1 + q_2) + 0.1] * 3)

            answer[:] = [biased]
            sent.clear()
            folded = await preference(judge, a, b, swap_orders=True)
            assert abs(folded - 0.25) < 1e-6, folded
            orders = sorted(
                tuple(part["image_url"]["url"] for part in m[1]["content"][:2])
                for m in sent
            )
            assert orders == sorted([(url_a, url_b), (url_b, url_a)]), orders

            # Over a group, prepare encodes each image once for all its games.
            encoded.clear()
            sent.clear()
            members = [asyncio.create_task(asyncio.sleep(0, row)) for row in rows]
            rates = await win_rates(judge, members, schedule(4, None, 0), True)
            assert sorted(encoded) == sorted(float(i.mean()) for i in images)
            assert len(sent) == 12, len(sent)
            q = [0.2, 0.6, 0.4, 0.8]
            expected = [
                (0.5 + sum(qi / (qi + qj) for j, qj in enumerate(q) if j != i)) / 4
                for i, qi in enumerate(q)
            ]
            assert all(abs(r - e) < 1e-6 for r, e in zip(rates, expected, strict=True))

            # The scorer: one component per tag, scaled by the scorer's weight,
            # normalized by 0.2; a missing tag scores 0. A trailing full stop
            # after a decimal still reads the number.
            scorer = UnifiedRewardScorer(
                llm="llm",
                weight=2,
                score_tags=(
                    ScoreTag(name="Alignment Score"),
                    ScoreTag(name="Coherence Score", weight=0.5),
                    ScoreTag(name="Style Score", weight=0),
                ),
            )
            assert scorer.labels == (
                "alignment_score",
                "coherence_score",
                "style_score",
            )
            assert scorer.weights == (2.0, 1.0, 0.0)
            canned("Alignment Score (1-5): 4\nCoherence Score (1-5): 3.5.\n")
            raw = await scorer.score(a)
            assert raw == (4.0, 3.5, 0.0), raw
            normalized = scorer.normalized(torch.tensor(raw))
            assert torch.allclose(normalized, torch.tensor([0.8, 0.7, 0.0]))
            system, user = sent[-1]
            assert system["content"] == SYSTEM_PROMPT
            assert [part["type"] for part in user["content"]] == ["image_url", "text"]
            assert user["content"][0]["image_url"]["url"] == url_a
            assert user["content"][1]["text"] == DEFAULT_PROMPT_TEMPLATE.format(
                prompt=caption
            )

    Runtime(
        actors={"llm": _Canned(endpoint="http://unused/v1")},
        entry=_Check(),
        device="cpu",
    ).run()
    print(
        "[green]unified_reward: scorer tags, judge modes, layouts and folding[/green]"
    )
