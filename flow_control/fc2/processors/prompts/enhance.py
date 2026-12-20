"""Ask an LLM client actor for a caption or a rewritten prompt."""

import asyncio
import json
from collections.abc import Sequence

from torch import Tensor

from flow_control.fc2.llm import ChatOptions, LLMClient
from flow_control.fc2.llm.messages import messages, reply


async def chat(
    llm: LLMClient,
    prompt: str,
    images: Sequence[Tensor] = (),
    system_prompt: str = "You are a helpful assistant.",
    options: ChatOptions | None = None,
) -> str:
    """The reply text. Images are `[1, C, H, W]` in `[0, 1]`, on any device."""
    urls = [await llm.image_url(image) for image in images]
    result = await llm.chat_completion(messages(prompt, urls, system_prompt), options)
    return reply(result)


def reply_field(text: str, field: str) -> str:
    """The string under `field` of a reply that is one JSON object, for an
    enhancer instructed to answer in JSON."""
    try:
        value = json.loads(text)[field]
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(
            f"Expected a JSON object with the field {field!r}, got {text[:300]!r}"
        ) from error
    if not isinstance(value, str):
        raise ValueError(f"Field {field!r} of the reply is not a string: {value!r}")
    return value


if __name__ == "__main__":
    import torch
    from rich import print

    class _Echo:
        async def image_url(self, image: Tensor) -> str:
            return f"data:{tuple(image.shape)}"

        async def chat_completion(self, sent: list[dict], options: object) -> dict:
            kinds = [part["type"] for part in sent[1]["content"]]
            content = f"<think>plan</think>\n {sent[0]['role']}:{kinds} "
            return {"choices": [{"message": {"content": content}}]}

    image = torch.rand(1, 3, 8, 8)
    # A structural stand-in: the actor needs a runtime and an endpoint.
    reply_text = asyncio.run(chat(_Echo(), "describe", [image, image]))  # ty: ignore[invalid-argument-type]
    assert reply_text == "system:['image_url', 'image_url', 'text']", reply_text
    assert reply_field('{"prompt": " a cat ", "n": 1}', "prompt") == " a cat "
    for bad, field in (
        ('```json\n{"prompt": "x"}\n```', "prompt"),  # json.loads, as FC1
        ('{"other": "x"}', "prompt"),
        ('["x"]', "prompt"),
        ('{"n": 1}', "n"),
    ):
        try:
            reply_field(bad, field)
        except ValueError as error:
            print(f"rejected: {error}")
        else:
            raise AssertionError(f"{bad!r} must be rejected for {field!r}")
    print("[green]chat sends images before the text; JSON fields are read[/green]")
