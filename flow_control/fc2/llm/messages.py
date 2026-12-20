"""Chat message parts shared by everything that talks to an `LLMClient`."""

import base64
import io
from collections.abc import Sequence
from typing import Any

from torch import Tensor

from flow_control.utils.tensor import tensor_to_pil


def png_url(image: Tensor) -> str:
    """A host `[1, C, H, W]` image in `[0, 1]` as a PNG data URL. Blocking."""
    buffer = io.BytesIO()
    tensor_to_pil(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )


def messages(
    prompt: str, urls: Sequence[str] = (), system_prompt: str | None = None
) -> list[dict[str, Any]]:
    """An optional system turn and one user turn with the images before the text."""
    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": url}} for url in urls
    ]
    content.append({"type": "text", "text": prompt})
    turns: list[dict[str, Any]] = [{"role": "user", "content": content}]
    if system_prompt is not None:
        turns.insert(0, {"role": "system", "content": system_prompt})
    return turns


def reply(result: dict[str, Any]) -> str:
    """The text of the first choice of a chat completion."""
    return result["choices"][0]["message"]["content"]
