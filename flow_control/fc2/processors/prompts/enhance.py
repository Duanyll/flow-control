"""Ask an LLM client actor for a caption or a rewritten prompt."""

import asyncio
import base64
import io
from collections.abc import Sequence
from typing import Any

from torch import Tensor

from flow_control.fc2.llm import ChatOptions, LLMClient
from flow_control.fc2.runtime import host
from flow_control.utils.tensor import tensor_to_pil


def _png_url(image: Tensor) -> str:
    buffer = io.BytesIO()
    tensor_to_pil(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )


def messages(prompt: str, urls: Sequence[str], system_prompt: str) -> list[dict]:
    """One system turn and one user turn with the images before the text."""
    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": url}} for url in urls
    ]
    content.append({"type": "text", "text": prompt})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


async def chat(
    llm: LLMClient,
    prompt: str,
    images: Sequence[Tensor] = (),
    system_prompt: str = "You are a helpful assistant.",
    options: ChatOptions | None = None,
) -> str:
    """The reply text. Images are `[1, C, H, W]` in `[0, 1]`, on any device."""
    urls = [await asyncio.to_thread(_png_url, await host(image)) for image in images]
    result = await llm.chat_completion(messages(prompt, urls, system_prompt), options)
    return result["choices"][0]["message"]["content"].strip()


if __name__ == "__main__":
    import torch
    from rich import print

    class _Echo:
        async def chat_completion(self, sent: list[dict], options: object) -> dict:
            kinds = [part["type"] for part in sent[1]["content"]]
            return {
                "choices": [{"message": {"content": f" {sent[0]['role']}:{kinds} "}}]
            }

    image = torch.rand(1, 3, 8, 8)
    # A structural stand-in: the actor needs a runtime and an endpoint.
    reply = asyncio.run(chat(_Echo(), "describe", [image, image]))  # ty: ignore[invalid-argument-type]
    assert reply == "system:['image_url', 'image_url', 'text']", reply
    assert _png_url(image).startswith("data:image/png;base64,iVBOR")
    print("[green]chat sends images before the text and strips the reply[/green]")
