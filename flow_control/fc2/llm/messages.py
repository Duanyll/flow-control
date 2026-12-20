"""Chat message parts and reply parsing shared by everything that talks to an `LLMClient`."""

import base64
import io
import json
import re
from collections.abc import Sequence
from typing import Any

import json5
from torch import Tensor

from flow_control.utils.tensor import tensor_to_pil


def png_url(image: Tensor) -> str:
    """A host `[1, C, H, W]` image in `[0, 1]` as a PNG data URL. Blocking."""
    buffer = io.BytesIO()
    tensor_to_pil(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )


def text_part(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def image_part(url: str) -> dict[str, Any]:
    """`url` is usually `await llm.image_url(image)`."""
    return {"type": "image_url", "image_url": {"url": url}}


def turns(
    content: str | Sequence[dict[str, Any]], system_prompt: str | None = None
) -> list[dict[str, Any]]:
    """An optional system turn and one user turn: plain text, or parts in their order."""
    user = content if isinstance(content, str) else list(content)
    result: list[dict[str, Any]] = [{"role": "user", "content": user}]
    if system_prompt is not None:
        result.insert(0, {"role": "system", "content": system_prompt})
    return result


def messages(
    prompt: str, urls: Sequence[str] = (), system_prompt: str | None = None
) -> list[dict[str, Any]]:
    """An optional system turn and one user turn with the images before the text,
    or the plain prompt without images."""
    parts = [*map(image_part, urls), text_part(prompt)]
    return turns(parts if urls else prompt, system_prompt)


def reply(result: dict[str, Any], strip_think: bool = True) -> str:
    """The text of the first choice of a chat completion. `strip_think` drops
    everything up to the last `</think>` and the whitespace around the rest."""
    choices = result.get("choices")
    if not choices:
        raise ValueError(f"The chat completion has no choices: {str(result)[:300]}")
    content = choices[0]["message"].get("content") or ""
    if strip_think and "</think>" in content:
        content = content.split("</think>")[-1].strip()
    return content


def is_chinese_text(text: str) -> bool:
    return any("一" <= char <= "\u9fff" for char in text)


def _last_fenced_block(text: str) -> str:
    """The last ```json or ``` block, or the whole text without one."""
    blocks = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    return blocks[-1] if blocks else text


def _last_json_value(text: str) -> str:
    """The balanced object or array that ends at the last `}` or `]`, or ''."""
    text = text.strip()
    end = max(text.rfind("}"), text.rfind("]"))
    if end < 0:
        return ""
    close = text[end]
    open_ = "{" if close == "}" else "["
    level = 0
    for i in range(end, -1, -1):
        if text[i] == close:
            level += 1
        elif text[i] == open_:
            level -= 1
            if level == 0:
                return text[i : end + 1]
    return ""


def parse_llm_json_output(output: str) -> Any:
    """The last JSON value in an LLM reply, or None.

    Reads after the last `</think>`, prefers the last fenced block, falls back to
    the last balanced object or array, and parses with json5 (comments, trailing
    commas), then with json after stripping comments.
    """
    if "</think>" in output:
        output = output.split("</think>")[-1]
    candidate = _last_fenced_block(output)
    try:
        return json5.loads(candidate)
    except ValueError:
        pass
    value = _last_json_value(candidate) or _last_json_value(output)
    if not value:
        return None
    try:
        return json5.loads(value)
    except ValueError:
        pass
    uncommented = re.sub(r"/\*[\s\S]*?\*/", "", re.sub(r"//.*", "", value))
    try:
        return json.loads(uncommented)
    except json.JSONDecodeError:
        return None


if __name__ == "__main__":
    from rich import print

    turn = messages("describe", ["data:a", "data:b"], "system")
    assert [part["type"] for part in turn[1]["content"]] == [
        "image_url",
        "image_url",
        "text",
    ]
    assert messages("describe") == [{"role": "user", "content": "describe"}]
    ordered = turns([text_part("before"), image_part("data:a"), text_part("after")])
    assert [part["type"] for part in ordered[0]["content"]] == [
        "text",
        "image_url",
        "text",
    ]

    def completion(content: str) -> dict[str, Any]:
        return {"choices": [{"message": {"content": content}}]}

    assert reply(completion(" plain ")) == " plain "
    assert reply(completion("<think>a</think> b </think>\n c ")) == "c"
    assert reply(completion("<think>a</think> b"), strip_think=False) == (
        "<think>a</think> b"
    )

    cases: dict[str, Any] = {
        'Sure: {"a": 1}': {"a": 1},
        '```json\n{"a": [1, 2,],}\n```\nand ```\n{"b": 2}\n```': {"b": 2},
        '<think>{"x": 0}</think>\n{"a": 1 // why\n}': {"a": 1},
        "[1, 2] then [3]": [3],
        "no json here": None,
        '{"a": 1': None,
    }
    for text, expected in cases.items():
        assert parse_llm_json_output(text) == expected, (text, expected)
    assert is_chinese_text("一只猫") and not is_chinese_text("a cat")
    print("[green]messages: layouts, reply stripping and JSON parsing pass[/green]")
