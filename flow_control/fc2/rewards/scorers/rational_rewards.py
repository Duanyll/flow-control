"""RationalRewards judges: a RationalRewards-8B model behind an `llm` actor rates a
generated or edited image on a rubric of 1-4 aspects, and the N/A-aware mean of
the chosen aspects, mapped to [0, 1], is the reward.

`rational_rewards_t2i` judges a generated image against its prompt on three
aspects. `rational_rewards_edit` judges an edited image against the source image
(`reference_images[0]`) and the instruction, adding Image Faithfulness. Both
score `overall` first; with `expose_aspects` each aspect follows as a zero-weight
component, logged as `<label>/<aspect>` without training on it. Prompts and
rubrics are Flow-Factory's, verbatim.
"""

import asyncio
import re
from abc import abstractmethod
from typing import Any, ClassVar, Literal, Self

import aiohttp
from pydantic import PositiveInt, model_validator

from flow_control.fc2.llm import ChatOptions, LLMClient
from flow_control.fc2.llm.messages import image_part, reply, text_part, turns
from flow_control.fc2.runtime import ActorName, Row
from flow_control.utils.logging import get_logger

from ..base import BaseScorer, scorer_registry

logger = get_logger(__name__)


# Aspect key -> (numbered-block prefix, header) used during parsing.
SUPPORTED_ASPECTS: dict[str, tuple[str, str]] = {
    "text_faithfulness": ("1.", "Text Faithfulness"),
    "physical_quality": ("2.", "Physical and Visual Quality"),
    "text_rendering": ("3.", "Text Rendering"),
}

# The edit rubric inserts Image Faithfulness as aspect 2 and numbers the shared
# aspects one lower.
SUPPORTED_EDIT_ASPECTS: dict[str, tuple[str, str]] = {
    "text_faithfulness": ("1.", "Text Faithfulness"),
    "image_faithfulness": ("2.", "Image Faithfulness"),
    "physical_quality": ("3.", "Physical and Visual Quality"),
    "text_rendering": ("4.", "Text Rendering"),
}

RATIONAL_T2I_SYSTEM_PROMPT = (
    "You are an expert image generation evaluator. Your task is to evaluate the "
    "quality of a generated image based on a user instruction. Afterwards, you "
    "need to suggest how to refine the original user request to produce better "
    "image generation (if any)."
)

RATIONAL_EDIT_SYSTEM_PROMPT = (
    "You are an expert image editing evaluator. Your task is to evaluate the "
    "quality of an edited image based on a source image and a user instruction. "
    "Afterwards, you need to suggest how to refine the original user request to "
    "produce better image edits (if any)."
)

# One literal without an `<image>` token, so prompts may contain that text.
T2I_SCORING_PROMPT_SUFFIX = """

To do this, you must first assess the image on three critical aspects, provide justifications and absolute scores in 1-4 scale.

### Critical Aspects & Scoring Rubric
**1. Text Faithfulness** (How accurately does the output follow the instruction?)
- **4 (Full match):** All key elements (objects, colors, actions) are represented exactly as described. No hallucinations or unrequested changes.
- **3 (Minor mismatch):** Most key elements are present, but minor details are missing, incorrect, or slightly inaccurate.
- **2 (Some mismatch):** Some key elements are missing, altered, or interpreted incorrectly.
- **1 (Major deviations):** Key elements are completely missing, altered, or contradicted. Instruction is ignored.

**2. Physical and Visual Quality** (Technical errors, composition, realism, and physics)
- **4 (No noticeable flaws):** The image is physically plausible (correct lighting, shadows, geometry, anatomy). No visible artifacts (seams, blurring, noise).
- **3 (Minor flaws):** Small inaccuracies that are noticeable but not strongly disruptive (e.g., slight lighting mismatch, minor texture issues).
- **2 (Some flaws):** Clear physical or visual errors that disrupt the image (e.g., incorrect perspective, "floating" objects, wrong shadow direction, obvious seams).
- **1 (Severe flaws):** Major physical/visual errors (e.g., impossible geometry, distorted anatomy, garbled objects, severe artifacts).

**3. Text Rendering** (Only if the instruction involves generating text)
- **4 (Full match):** Text is correct, legible, and integrated well.
- **3 (Mostly match):** Minor misspellings or inconsistent capitalization.
- **2 (Partial match):** Major misspellings or distorted text.
- **1 (Major deviations):** Text is unreadable, severely distorted, or missing. (Use N/A if no text generation is required).

### Scoring Methodology (CRITICAL)
During assessment for each aspect, recall the initial user request and the scoring rubrics of the aspect, provide scores with detailed justifications for the generated image and reflect fine-grained preferences.
1. **Anchor:** Have a global inspection based on the user request and the resulting generation. Determine the rough integer score level (1, 2, 3, or 4) according to the definitions provided.
2. **Justify and Adjust:** Do careful visual analysis and identify specific flaws in generation. Justify the score with concrete evidence and scoring logic. Fine-tune this anchor score into a float value. Add small increments for exceptional execution or deduct points for specific flaws.
   - *Example:* deduct points from 4.0 for slight flaws if the assessed dimension is close to satisfaction. add increments from 1.0 or 2.0 based on severity of flaws.

Afterwards, try to construct a refined user request that helps the visual generation model to produce better image generation.
Think of the weaknesses identified in the judgement, then map them to instruction details and apply specific fixes.
Provide a final new user request that enrich the initial user request.

Output your evaluation in the following format:
# User Request Analysis
[ understanding the user request, try to analyze or decompose the user request deeper. Think of what the request might imply or what needs to be inferred to successfully execute the request. ]
# Detailed Judgement
1. Text Faithfulness:
## Justification: [ Analysis of the user request and the assessment of the resulting generation. How it comes to a final score. ]
## Score: [ float score ]
2. Physical and Visual Quality:
## Justification: [ Similar to above. Analysis and assessment. ]
## Score: [ float score ]
3. Text Rendering:
## Justification: [ Similar to above. Analysis and assessment. ]
## Score: [ float score or N/A ]
# Summary: [ Summary of the evaluation ]

# User Request Refinement:
## Refinement Comments: [Specific suggestions for improving the user request]
## Refined Request: [The improved, more specific user request for generation like a standard user instruction]"""

# Flow-Factory's `COMMON_TASK_GUIDELINE`; `RationalRewardsEditScorer.parts`
# prepends the "Give your analysis..." preamble.
EDIT_SCORING_PROMPT_SUFFIX = """To do this, you must first assess the image on four critical aspects, provide justifications and absolute scores in 1-4 scale.

### Critical Aspects & Scoring Rubric
**1. Text Faithfulness** (How accurately does the output follow the instruction?)
- **4 (Full match):** All key elements (objects, colors, actions) are represented exactly as described. No hallucinations or unrequested changes.
- **3 (Minor mismatch):** Most key elements are present, but minor details are missing, incorrect, or slightly inaccurate.
- **2 (Some mismatch):** Some key elements are missing, altered, or interpreted incorrectly.
- **1 (Major deviations):** Key elements are completely missing, altered, or contradicted. Instruction is ignored.

**2. Image Faithfulness** (How well are the non-edited parts and key input elements preserved?)
- **4 (Uses input fully):** All relevant elements from the input (background, style, lighting, identity) are accurately preserved or transformed as instructed.
- **3 (Minor mismatch):** Most relevant elements are preserved, but a few aspects (e.g., background details, lighting consistency) are missing or incorrectly handled.
- **2 (Partial mismatch):** Some elements are carried over, but key aspects of the original image are lost or distorted.
- **1 (Fails to use input):** Key elements of the input image are ignored, misinterpreted, or destroyed.

**3. Physical and Visual Quality** (Technical errors, composition, realism, and physics)
- **4 (No noticeable flaws):** The image is physically plausible (correct lighting, shadows, geometry, anatomy). No visible artifacts (seams, blurring, noise).
- **3 (Minor flaws):** Small inaccuracies that are noticeable but not strongly disruptive (e.g., slight lighting mismatch, minor texture issues).
- **2 (Some flaws):** Clear physical or visual errors that disrupt the image (e.g., incorrect perspective, "floating" objects, wrong shadow direction, obvious seams).
- **1 (Severe flaws):** Major physical/visual errors (e.g., impossible geometry, distorted anatomy, garbled objects, severe artifacts).

**4. Text Rendering** (Only if the instruction involves generating text)
- **4 (Full match):** Text is correct, legible, and integrated well.
- **3 (Mostly match):** Minor misspellings or inconsistent capitalization.
- **2 (Partial match):** Major misspellings or distorted text.
- **1 (Major deviations):** Text is unreadable, severely distorted, or missing. (Use N/A if no text generation is required).

### Scoring Methodology (CRITICAL)
During assessment for each aspect, recall the initial user request, source image and the scoring rubrics of the aspect, provide scores with detailed justifications for each image and reflect fine-grained preferences.
1. **Anchor:** Have a global inspection based on the user request and the resulting generation. Determine the rough integer score level (1, 2, 3, or 4) according to the definitions provided .
2. **Justify and Adjust:** Do careful visual analysis and identify specific flaws in generation. Justify the score with concrete evidence and scoring logic. Fine-tune this anchor score into a float value. Add small increments for exceptional execution or deduct points for specific flaws.
   - *Example:* deduct points from 4.0 for slight flaws if the assessed dimension is close to satisfaction. add increments from 1.0 or 2.0 based on severity of flaws.

Afterwards, try to construct a refined user request that helps the visual generation model to produce better image edits.
Think of the weaknesses identified in the judgement, then map them to instruction details and apply specific fixes.
Provide a final new user request that enrich the initial user request.

Output your evaluation in the following format:
# User Request Analysis
[ understanding the user request, try to analyze or decompose the user request deeper. Think of what the request might imply or what needs to be inferred to successfully execute the request. ]
# Detailed Judgement
1. Text Faithfulness:
## Justification: [ Analysis of the user request and the assessment of the resulting generation. How it comes to a final score. ]
## Score: [ float score ]
2. Image Faithfulness:
## Justification: [ Similar to above. Analysis and assessment. ]
## Score: [ float score ]
3. Physical and Visual Quality:
## Justification: [ Similar to above. Analysis and assessment. ]
## Score: [ float score ]
4. Text Rendering:
## Justification: [ Similar to above. Analysis and assessment. ]
## Score: [ float score or N/A ]
# Summary: [ Summary of the evaluation ]

# User Request Refinement:
## Refinement Comments: [Specific suggestions for improving the user request]
## Refined Request: [The improved, more specific user request for editing like a standard user instruction]"""


_SCORE_LINE_RE = re.compile(r"(?:##\s*)?Score\s*:\s*(.+)$", re.IGNORECASE)
_LEADING_NUMBER_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)")


def _extract_numeric_score(value: str) -> float | str:
    """The leading number of a captured score, or `"N/A"`."""
    stripped = value.strip()
    if stripped.upper().startswith("N/A"):
        return "N/A"
    match = _LEADING_NUMBER_RE.match(stripped)
    if match is None:
        raise ValueError(f"Could not extract a numeric score from {value!r}")
    return float(match.group(1))


def _block_score(lines: list[str]) -> float | str | None:
    """The value on a block's first `Score:` line, None without one."""
    for line in lines:
        match = _SCORE_LINE_RE.search(line.strip())
        if match is not None:
            return _extract_numeric_score(match.group(1))
    return None


def _opens(line: str, prefix: str, header: str, numbered: bool) -> bool:
    """A stripped line opens an aspect's block: `1. Text Faithfulness` when
    numbered, `Text Faithfulness:` otherwise."""
    if numbered:
        return line.startswith(prefix) and header in line
    return line.startswith(f"{header}:")


def _split_blocks(
    text: str, aspects: dict[str, tuple[str, str]], numbered: bool
) -> dict[str, list[str]] | None:
    """Each aspect's lines from its header to the next aspect's header, or None
    when no header opened a block."""
    blocks: dict[str, list[str]] = {key: [] for key in aspects}
    current: str | None = None
    for line in text.splitlines():
        current = next(
            (
                key
                for key, (prefix, header) in aspects.items()
                if _opens(line.strip(), prefix, header, numbered)
            ),
            current,
        )
        if current is not None:
            blocks[current].append(line)
    return None if current is None else blocks


def parse_scores_from_detailed_judgement(
    text: str, aspects: dict[str, tuple[str, str]] = SUPPORTED_ASPECTS
) -> dict[str, float | str | None]:
    """Every aspect's score: a float, `"N/A"`, or None when its block or score
    line is missing. Numbered headers take precedence over bare ones, and
    nothing from `# Summary:` on counts. A score that is neither a number nor
    N/A raises ValueError."""
    summary = text.find("# Summary:")
    if summary != -1:
        text = text[:summary]
    blocks = _split_blocks(text, aspects, numbered=True)
    if blocks is None:
        blocks = _split_blocks(text, aspects, numbered=False) or {}
    return {key: _block_score(blocks.get(key, [])) for key in aspects}


def unit_score(value: float | str | None) -> float | None:
    """A 1-4 aspect score clamped and mapped to [0, 1]; None for N/A or missing."""
    if value is None or value == "N/A":
        return None
    return (max(1.0, min(4.0, float(value))) - 1.0) / 3.0


_TRANSPORT_ERRORS = (aiohttp.ClientError, TimeoutError, ValueError)
"""What an attempt may fail with: connection errors, error statuses that
survived the client's own retries, and replies without choices."""


class _RationalRewards(BaseScorer):
    """One judge request per candidate, retried; a candidate the judge could not
    rate scores 0.0 on every component, with a warning."""

    llm: ActorName[LLMClient]
    options: ChatOptions = ChatOptions()
    """Over the actor's options, field by field."""
    aspects: tuple[str, ...]
    """Rubric aspects averaged into `overall`."""
    expose_aspects: bool = True
    """Follow `overall` with each aspect's score as a zero-weight component."""
    max_retries: PositiveInt = 5
    """Attempts at the judge request. They back off 1, 2, 4, ... seconds (at most
    30) and run the actor's own `retries` inside each."""

    supported_aspects: ClassVar[dict[str, tuple[str, str]]]
    """Aspect key to (numbered-block prefix, header) in this rubric."""
    system_prompt: ClassVar[str]

    @model_validator(mode="after")
    def _known_aspects(self) -> Self:
        unknown = [a for a in self.aspects if a not in self.supported_aspects]
        if unknown:
            raise ValueError(
                f"Unknown {self.label} aspects {unknown}; "
                f"supported: {sorted(self.supported_aspects)}"
            )
        if not self.aspects:
            raise ValueError(f"{self.label} requires at least one aspect.")
        return self

    @property
    def labels(self) -> tuple[str, ...]:
        return ("overall", *self.aspects) if self.expose_aspects else ("overall",)

    @property
    def weights(self) -> tuple[float, ...]:
        return (self.weight,) + (0.0,) * (len(self.labels) - 1)

    @abstractmethod
    async def parts(self, llm: LLMClient, row: Row) -> list[dict[str, Any]] | None:
        """The user turn's text and image parts in order, or None when the row
        lacks an input, which scores 0.0."""

    async def ask(self, llm: LLMClient, parts: list[dict[str, Any]]) -> str | None:
        """The judge's reply with its think tags kept, None after the last
        failed attempt."""
        sent = turns(parts, self.system_prompt)
        for attempt in range(self.max_retries):
            try:
                result = await llm.chat_completion(sent, self.options)
                return reply(result, strip_think=False)
            except _TRANSPORT_ERRORS as error:
                if attempt + 1 == self.max_retries:
                    logger.warning(
                        f"{self.label} judge failed after {self.max_retries} attempts: {error}"
                    )
                else:
                    await asyncio.sleep(min(2.0**attempt, 30.0))
        return None

    async def score(self, row: Row) -> tuple[float, ...]:
        llm = self.llm.get()
        zeros = (0.0,) * len(self.labels)
        parts = await self.parts(llm, row)
        text = None if parts is None else await self.ask(llm, parts)
        if text is None:
            return zeros
        if not text:
            logger.warning(f"{self.label} judge returned empty content.")
            return zeros
        try:
            parsed = parse_scores_from_detailed_judgement(text, self.supported_aspects)
        except ValueError as error:
            logger.warning(
                f"{self.label} failed to parse judge response ({error}): {text[:200]}"
            )
            return zeros
        units = [unit_score(parsed[aspect]) for aspect in self.aspects]
        usable = [unit for unit in units if unit is not None]
        overall = sum(usable) / len(usable) if usable else 0.0
        if not self.expose_aspects:
            return (overall,)
        return (overall, *(0.0 if unit is None else unit for unit in units))


@scorer_registry.register("rational_rewards_t2i")
class RationalRewardsT2IScorer(_RationalRewards):
    """A generated image against its prompt."""

    type: Literal["rational_rewards_t2i"] = "rational_rewards_t2i"
    aspects: tuple[str, ...] = (
        "text_faithfulness",
        "physical_quality",
        "text_rendering",
    )

    supported_aspects: ClassVar[dict[str, tuple[str, str]]] = SUPPORTED_ASPECTS
    system_prompt: ClassVar[str] = RATIONAL_T2I_SYSTEM_PROMPT

    async def parts(self, llm: LLMClient, row: Row) -> list[dict[str, Any]]:
        before = (
            f"User Instruction: {row['prompt']}\n"
            "You are provided with one image:\n"
            "1. Generated Image "
        )
        return [
            text_part(before),
            image_part(await llm.image_url(row["clean_image"])),
            text_part(T2I_SCORING_PROMPT_SUFFIX),
        ]


@scorer_registry.register("rational_rewards_edit")
class RationalRewardsEditScorer(_RationalRewards):
    """An edited image (`clean_image`) against the source image
    (`reference_images[0]`) and the instruction. A row without a source image
    scores 0.0, with a warning."""

    type: Literal["rational_rewards_edit"] = "rational_rewards_edit"
    aspects: tuple[str, ...] = (
        "text_faithfulness",
        "image_faithfulness",
        "physical_quality",
        "text_rendering",
    )

    supported_aspects: ClassVar[dict[str, tuple[str, str]]] = SUPPORTED_EDIT_ASPECTS
    system_prompt: ClassVar[str] = RATIONAL_EDIT_SYSTEM_PROMPT

    async def parts(self, llm: LLMClient, row: Row) -> list[dict[str, Any]] | None:
        references = row.get("reference_images")
        if not references:
            logger.warning(
                f"{self.label} got a sample without a source image; scoring 0.0."
            )
            return None
        source, edited = await asyncio.gather(
            llm.image_url(references[0]), llm.image_url(row["clean_image"])
        )
        head = (
            f"User Instruction: {row['prompt']}\n"
            "You are provided with two images:\n"
            "1. Source Image "
        )
        after = (
            "\n\nGive your analysis and judgement following guidelines in the "
            "system prompt. \n\n" + EDIT_SCORING_PROMPT_SUFFIX
        )
        return [
            text_part(head),
            image_part(source),
            text_part("\n2. Edited Image "),
            image_part(edited),
            text_part(after),
        ]


if __name__ == "__main__":
    import torch
    from rich import print

    from flow_control.fc2.runtime import Entry, Runtime

    T2I_REPLY = """# User Request Analysis
The user wants a red cube on a wooden table.
# Detailed Judgement
1. Text Faithfulness:
## Justification: The cube is red and on a table.
## Score: 3.5
2. Physical and Visual Quality:
## Justification: Lighting looks plausible.
## Score: 4.0
3. Text Rendering:
## Justification: No text required.
## Score: N/A
# Summary: Good generation. Score: 9.9 should be ignored.
"""
    EDIT_REPLY = """# Detailed Judgement
1. Text Faithfulness:
## Score: 4.0
2. Image Faithfulness:
## Score: 3.0
3. Physical and Visual Quality:
## Score: 0.5
4. Text Rendering:
## Score: N/A
"""
    assert parse_scores_from_detailed_judgement(T2I_REPLY) == {
        "text_faithfulness": 3.5,
        "physical_quality": 4.0,
        "text_rendering": "N/A",
    }
    # Bare headers when nothing is numbered; a missing block is None.
    bare = "Text Faithfulness: fine\nScore: 2.5 points\nText Rendering:\nScore: 1"
    assert parse_scores_from_detailed_judgement(bare) == {
        "text_faithfulness": 2.5,
        "physical_quality": None,
        "text_rendering": 1.0,
    }

    script: list[str | Exception] = []
    sent: list[list[dict[str, Any]]] = []

    class _Judge(LLMClient):
        """Answers from `script`, in order, and records what was sent."""

        async def chat_completion(
            self, messages: list[dict[str, Any]], options: ChatOptions | None = None
        ) -> dict[str, Any]:
            sent.append(messages)
            answer = script.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return {"choices": [{"message": {"content": answer}}]}

    def unit(value: float) -> float:
        return (value - 1) / 3

    class _Check(Entry):
        async def main(self) -> None:
            generator = torch.Generator().manual_seed(0)
            image, source = torch.rand(2, 1, 3, 24, 40, generator=generator)
            t2i = RationalRewardsT2IScorer(llm="llm")
            script.append(T2I_REPLY)
            overall = (unit(3.5) + unit(4.0)) / 2
            scores = await t2i.score(Row(prompt="a red cube", clean_image=image))
            assert scores == (overall, unit(3.5), unit(4.0), 0.0), scores
            system, user = sent.pop()
            assert system == {"role": "system", "content": RATIONAL_T2I_SYSTEM_PROMPT}
            assert [p["type"] for p in user["content"]] == ["text", "image_url", "text"]
            assert user["content"][0]["text"].startswith("User Instruction: a red cube")

            # One component when aspects stay hidden; `weight` scales overall.
            hidden = RationalRewardsT2IScorer(
                llm="llm", expose_aspects=False, weight=2, aspects=["physical_quality"]
            )
            assert (hidden.labels, hidden.weights) == (("overall",), (2.0,))
            assert t2i.weights == (1.0, 0.0, 0.0, 0.0)
            script.append(T2I_REPLY)
            assert await hidden.score(Row(prompt="p", clean_image=image)) == (1.0,)
            sent.clear()

            # The source goes first, then the edited image; one failed attempt
            # is retried. A score below 1 clamps to 0.
            edit = RationalRewardsEditScorer(llm="llm", max_retries=2)
            script.extend([aiohttp.ClientConnectionError("down"), EDIT_REPLY])
            row = Row(prompt="blue sky", clean_image=image, reference_images=[source])
            scores = await edit.score(row)
            assert scores == ((1 + unit(3) + 0) / 3, 1, unit(3), 0, 0), scores
            assert len(sent) == 2 and sent[0] == sent[1]
            content = sent.pop()[1]["content"]
            assert [p["type"] for p in content] == ["text", "image_url"] * 2 + ["text"]
            llm = edit.llm.get()
            urls = [await llm.image_url(source), await llm.image_url(image)]
            assert [
                content[1]["image_url"]["url"],
                content[3]["image_url"]["url"],
            ] == urls
            sent.clear()

            # Zero without a source image (no request), after the last failed
            # attempt, and on a score that is no number.
            zeros = (0.0,) * 5
            assert await edit.score(Row(prompt="x", clean_image=image)) == zeros
            assert not sent
            once = RationalRewardsEditScorer(llm="llm", max_retries=1)
            script.extend(
                [ValueError("no choices"), "1. Text Faithfulness:\nScore: high"]
            )
            assert await once.score(row) == zeros
            assert await once.score(row) == zeros
            assert not script and len(sent) == 2

    Runtime(
        actors={"llm": _Judge(endpoint="http://unused/v1")},
        entry=_Check(),
        device="cpu",
    ).run()
    try:
        RationalRewardsEditScorer(llm="llm", aspects=["text_faithfulness", "color"])
    except ValueError as error:
        assert "['color']" in str(error), error
    else:
        raise AssertionError("an unknown aspect must be rejected")
    print("[green]rational_rewards: parsing, layouts, retries and fallbacks[/green]")
