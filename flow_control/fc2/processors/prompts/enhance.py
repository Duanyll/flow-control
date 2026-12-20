"""Ask an LLM client actor for a caption or a rewritten prompt."""

import asyncio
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
    return reply(result).strip()


if __name__ == "__main__":
    import torch
    from rich import print

    class _Echo:
        async def image_url(self, image: Tensor) -> str:
            return f"data:{tuple(image.shape)}"

        async def chat_completion(self, sent: list[dict], options: object) -> dict:
            kinds = [part["type"] for part in sent[1]["content"]]
            return {
                "choices": [{"message": {"content": f" {sent[0]['role']}:{kinds} "}}]
            }

    image = torch.rand(1, 3, 8, 8)
    # A structural stand-in: the actor needs a runtime and an endpoint.
    reply_text = asyncio.run(chat(_Echo(), "describe", [image, image]))  # ty: ignore[invalid-argument-type]
    assert reply_text == "system:['image_url', 'image_url', 'text']", reply_text
    print("[green]chat sends images before the text and strips the reply[/green]")
