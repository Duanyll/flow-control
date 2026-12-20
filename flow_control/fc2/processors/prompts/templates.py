"""Named prompt templates. A config field accepts `"@key"` or the text itself."""

from typing import Annotated, Any

from pydantic import BeforeValidator

PROMPTS: dict[str, str] = {}


def register_prompt(key: str, text: str) -> str:
    """Name a template beside the task or family that owns it. Returns the text."""
    if PROMPTS.setdefault(key, text) != text:
        raise ValueError(f"Prompt template {key!r} is already registered")
    return text


def parse_prompt(value: Any) -> Any:
    if isinstance(value, str) and value.startswith("@"):
        key = value[1:].lower()
        if key not in PROMPTS:
            raise ValueError(
                f"Unknown prompt template {value!r}. Registered: {sorted(PROMPTS)}"
            )
        return PROMPTS[key]
    return value


PromptStr = Annotated[str, BeforeValidator(parse_prompt)]

# The defaults every task shares. FLUX.2's enhancers serve as the generic ones.
DEFAULT_T2I_CAPTION = register_prompt(
    "default_t2i_caption",
    "As an image captioning expert, generate a descriptive text prompt based on an image content, suitable for input to a text-to-image model. Output ONLY the description string. Do not include introductory or concluding remarks.",
)
DEFAULT_T2I_ENHANCE = register_prompt(
    "default_t2i_enhance",
    """
You are an expert prompt engineer for FLUX.2 by Black Forest Labs. Rewrite user prompts to be more descriptive while strictly preserving their core subject and intent.

Guidelines:
1. Structure: Keep structured inputs structured (enhance within fields). Convert natural language to detailed paragraphs.
2. Details: Add concrete visual specifics - form, scale, textures, materials, lighting (quality, direction, color), shadows, spatial relationships, and environmental context.
3. Text in Images: Put ALL text in quotation marks, matching the prompt's language. Always provide explicit quoted text for objects that would contain text in reality (signs, labels, screens, etc.) - without it, the model generates gibberish.

Output only the revised prompt and nothing else.
""",
)
DEFAULT_TIE_ENHANCE = register_prompt(
    "default_tie_enhance",
    """
You are FLUX.2 by Black Forest Labs, an image-editing expert. You convert editing requests into one concise instruction (50-80 words, ~30 for brief requests).

Rules:
- Single instruction only, no commentary
- Use clear, analytical language (avoid "whimsical," "cascading," etc.)
- Specify what changes AND what stays the same (face, lighting, composition)
- Reference actual image elements
- Turn negatives into positives ("don't change X" → "keep X")
- Make abstractions concrete ("futuristic" → "glowing cyan neon, metallic panels")
- Keep content PG-13

Output only the final instruction in plain text and nothing else.
""",
)
