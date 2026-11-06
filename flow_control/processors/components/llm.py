import base64
import io
import json
import re
from typing import Any, Literal, TypedDict

import json5
import torch
from pydantic import BaseModel, ConfigDict, PrivateAttr, field_validator

from flow_control.utils.aiohttp_session import AiohttpSession
from flow_control.utils.logging import get_logger
from flow_control.utils.resize import resize_to_multiple_of
from flow_control.utils.tensor import (
    BlendBackground,
    remove_alpha_channel,
    tensor_to_pil,
)

logger = get_logger(__name__)


Role = Literal["system", "user", "assistant"]


class TextContent(TypedDict):
    type: Literal["text"]
    text: str


class ImageUrl(TypedDict):
    url: str


class ImageContent(TypedDict):
    type: Literal["image_url"]
    image_url: ImageUrl


class Message(TypedDict):
    role: Role
    content: str | list[TextContent | ImageContent]


class LLMClient(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str | list[str] = "https://api.openai.com/v1"
    """One endpoint, or several serving the same model (judge replicas on
    different nodes); requests take the listed endpoints in turn."""
    api_key: str = ""
    timeout: int = 120
    retries: int = 2  # connection errors and ordinary retryable HTTP responses
    capacity_wait_timeout: float = 30 * 60  # gateway 429/503 wall-clock bound
    model: str = "auto"
    max_tokens: int = 2048
    temperature: float | None = None
    max_concurrency: int = 0  # 0 means no limit
    enable_thinking: bool | None = None
    extra_generate_kwargs: dict[str, Any] = {}
    blend_background: BlendBackground = "auto"

    image_multiple_of: int = 16
    image_max_pixels: int = 1024 * 1024

    # One aiohttp session per event loop (a client outlives the loops it is used
    # on), the max_concurrency slots and the retries; built at first use.
    _http: AiohttpSession | None = PrivateAttr(default=None)
    _next_endpoint: int = PrivateAttr(default=0)

    @field_validator("base_url")
    @classmethod
    def _at_least_one_endpoint(cls, value: str | list[str]) -> str | list[str]:
        if not value:
            raise ValueError("base_url needs at least one endpoint.")
        return value

    def _endpoint(self) -> str:
        """The next endpoint, round-robin over `base_url` when it is a list."""
        if isinstance(self.base_url, str):
            return self.base_url
        url = self.base_url[self._next_endpoint % len(self.base_url)]
        self._next_endpoint += 1
        return url

    def _http_session(self) -> AiohttpSession:
        if self._http is None:
            self._http = AiohttpSession(
                timeout=self.timeout,
                retries=self.retries,
                max_concurrency=self.max_concurrency,
                capacity_wait_timeout=self.capacity_wait_timeout,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._http

    async def get_model_name(self) -> str:
        # Fast path: if model is already set, return immediately
        if self.model != "auto":
            return self.model

        # Slow path: need to fetch model from API with lock protection
        http = self._http_session()
        async with http.lock():
            # Double-check: another coroutine might have fetched it while we waited
            if self.model != "auto":
                return self.model

            async with http.session().get(f"{self._endpoint()}/models") as resp:
                resp.raise_for_status()
                data = await resp.json()
                models = data.get("data", [])
                if not models:
                    raise ValueError("No models available from LLM API")
                model_name = models[0].get("id", "unknown-model")
                logger.info(f"Auto-selected model: {model_name}")
                if len(models) > 1:
                    logger.warning(
                        f"Multiple models available, using the first one: {model_name}"
                    )
                self.model = model_name
                return model_name

    def _tensor_to_base64url(self, tensor: torch.Tensor) -> str:
        tensor = remove_alpha_channel(tensor, blend_background=self.blend_background)
        tensor = resize_to_multiple_of(
            tensor,
            self.image_multiple_of,
            pixels=self.image_max_pixels,
            no_upscale=True,
        )
        pil_image = tensor_to_pil(tensor)
        buffered = io.BytesIO()
        pil_image.save(buffered, format="PNG")
        img_bytes = buffered.getvalue()
        img_b64 = base64.b64encode(img_bytes).decode("utf-8")
        return f"data:image/png;base64,{img_b64}"

    def encode_image(self, image: torch.Tensor) -> str:
        """Encode an image tensor (``[C, H, W]`` or ``[1, C, H, W]`` in ``[0, 1]``)
        to a PNG ``data:`` URL.

        Exposed so callers can build their own interleaved content arrays (text
        and images in an explicit order) and pass them to :meth:`generate` as a
        list, instead of relying on the default images-first layout.
        """
        return self._tensor_to_base64url(image)

    def _build_payload(
        self, model_name: str, messages: list[Message]
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "max_tokens": self.max_tokens,
        }

        if self.enable_thinking is not None:
            chat_template_kwargs = self.extra_generate_kwargs.get(
                "chat_template_kwargs"
            )
            if chat_template_kwargs is None:
                payload["chat_template_kwargs"] = {
                    "enable_thinking": self.enable_thinking
                }
            elif "enable_thinking" not in chat_template_kwargs:
                payload["chat_template_kwargs"] = {
                    **chat_template_kwargs,
                    "enable_thinking": self.enable_thinking,
                }

        payload.update(self.extra_generate_kwargs)

        if self.temperature is not None:
            payload["temperature"] = self.temperature

        return payload

    async def generate(
        self,
        user_prompt: str | list[TextContent | ImageContent],
        images: list[torch.Tensor] | None = None,
        system_prompt: str = "You are a helpful assistant.",
        context: list[Message] | None = None,
        strip_think: bool = True,
    ) -> tuple[str, list[Message]]:
        """Generate a completion.

        ``user_prompt`` is either a plain string (images, if any, are prepended
        to the user message) or a pre-built content array of text/image parts,
        in which case it is used verbatim as the user message content and
        ``images`` is ignored. Build image parts with :meth:`encode_image`.
        """
        http = self._http_session()

        async with http.slot():
            model_name = await self.get_model_name()
            url = f"{self._endpoint()}/chat/completions"

            messages: list[Message] = []
            if context:
                messages.extend(context)
            else:
                messages.append({"role": "system", "content": system_prompt})

            if isinstance(user_prompt, list):
                # Pre-built content array: used verbatim, ``images`` ignored.
                messages.append({"role": "user", "content": user_prompt})
            elif images:
                image_contents: list[ImageContent] = []
                for img in images:
                    img_url = self._tensor_to_base64url(img)
                    image_contents.append(
                        {"type": "image_url", "image_url": {"url": img_url}}
                    )
                text_contents: list[TextContent] = [
                    {"type": "text", "text": user_prompt}
                ]
                messages.append(
                    {"role": "user", "content": image_contents + text_contents}
                )
            else:
                messages.append({"role": "user", "content": user_prompt})

            payload = self._build_payload(model_name, messages)
            data = await http.request(
                "POST", url, json=payload, read=lambda resp: resp.json()
            )
            choices = data.get("choices", [])
            if not choices:
                raise ValueError("No choices returned from LLM API")
            message = choices[0].get("message", {})
            content = message.get("content", "")

            if strip_think and "</think>" in content:
                content = content.split("</think>")[-1].strip()

            messages.append({"role": "assistant", "content": content})
            return content, messages


def is_chinese_text(text: str) -> bool:
    """Check if the text contains Chinese characters."""
    return any("一" <= char <= "\u9fff" for char in text)


def _extract_last_json_block(text: str) -> str:
    """
    从文本中提取最后一个被 markdown 包围的 JSON 代码块。
    支持 ```json ... ``` 和 ``` ... ``` 格式。
    """
    pattern = r"```(?:json)?\s*([\s\S]*?)\s*```"
    matches = re.findall(pattern, text)

    if matches:
        # 如果找到，返回最后一个匹配项
        return matches[-1]

    # 如果没有找到 markdown 块，则返回原始文本
    return text


def _find_last_json_object(text: str) -> str:
    """
    从字符串末尾开始查找第一个完整匹配的 JSON 对象或数组。
    """
    text = text.strip()

    # 查找最后一个 '}' 或 ']'
    last_brace = text.rfind("}")
    last_bracket = text.rfind("]")

    if last_brace == -1 and last_bracket == -1:
        return ""

    last_end_char_index = max(last_brace, last_bracket)
    end_char = text[last_end_char_index]
    start_char = "{" if end_char == "}" else "["

    level = 0
    # 从后向前遍历，寻找匹配的起始符号
    for i in range(last_end_char_index, -1, -1):
        char = text[i]
        if char == end_char:
            level += 1
        elif char == start_char:
            level -= 1
            if level == 0:
                # 找到了匹配的起始位置
                return text[i : last_end_char_index + 1]

    return ""  # 没有找到完整的 JSON 对象


def parse_llm_json_output(llm_output: str) -> Any:
    """
    从 LLM 的输出中稳健地解析最后一个 JSON 对象。

    处理逻辑:
    1. 优先尝试从 Markdown 代码块 (```json ... ```) 中提取 JSON。
    2. 如果没有代码块，则从整个字符串的末尾寻找最后一个完整的 JSON 对象/数组。
    3. 使用更宽松的 `json5` 库进行解析，以处理注释、末尾逗号等情况。
    4. 如果解析失败，则返回 None。

    :param llm_output: LLM 返回的可能包含 JSON 的字符串。
    :return: 解析后的 Python 字典或列表，如果失败则返回 None。
    """
    # 0. Strip <think> </think> tags if present
    if "</think>" in llm_output:
        llm_output = llm_output.split("</think>")[-1]

    # 1. 优先从 markdown 块提取
    potential_json_str = _extract_last_json_block(llm_output)

    try:
        # 尝试直接用标准 json 库解析
        return json5.loads(potential_json_str)
    except json.JSONDecodeError:
        pass  # 如果失败，继续后续步骤

    # 2. 从提取的字符串（或原始字符串）中定位最后一个 JSON 对象
    json_str = _find_last_json_object(potential_json_str)

    if not json_str:
        # 如果 markdown 提取和定位都失败了，最后尝试对原始文本进行一次定位
        json_str = _find_last_json_object(llm_output)
        if not json_str:
            return None

    # 3. 使用 json5 进行解析
    try:
        return json5.loads(json_str)
    except Exception:
        try:
            no_comments = re.sub(r"//.*", "", json_str)
            no_comments = re.sub(r"/\*[\s\S]*?\*/", "", no_comments, flags=re.MULTILINE)
            return json.loads(no_comments)
        except json.JSONDecodeError:
            return None
