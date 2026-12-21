"""Non-streaming Images and native FC2 requests. Image inputs are bytes, never paths."""

import asyncio
import base64
import io
import json
import secrets
from collections.abc import Mapping
from typing import Any, Literal

from aiohttp import web
from PIL import Image
from pydantic import BaseModel, ConfigDict, FiniteFloat, NonNegativeInt, PositiveInt
from torch import Tensor

from flow_control.fc2.data.attachments import FIELDS
from flow_control.fc2.inference import Generation
from flow_control.fc2.runtime import Row
from flow_control.utils.tensor import pil_to_tensor, tensor_to_pil


class InvalidRequest(ValueError):
    def __init__(self, param: str, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.param = param
        self.status = status


class NativeRequest(BaseModel):
    recipe: str | None = None
    generation: Generation | None = None
    seed: int | None = None
    n: PositiveInt = 1
    row: dict[str, Any]

    def with_seed(self, generation: Generation) -> Generation:
        seed = secrets.randbits(63) if self.seed is None else self.seed
        return generation.model_copy(update={"seed": seed})


class ImagesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    prompt: str
    quality: str = "auto"
    size: str = "auto"
    n: PositiveInt = 1
    response_format: Literal["b64_json"] = "b64_json"
    output_format: Literal["png"] = "png"
    stream: bool = False
    user: str | None = None

    def row(self, images: list[bytes], mask: bytes | None) -> dict[str, Any]:
        if self.stream:
            raise InvalidRequest("stream", "Streaming is unavailable")
        raw: dict[str, Any] = {"prompt": self.prompt}
        if self.size != "auto":
            try:
                width, height = map(int, self.size.split("x"))
            except ValueError as error:
                raise InvalidRequest("size", "Expected WIDTHxHEIGHT or auto") from error
            raw["image_size"] = (height, width)
        if mask is not None:
            if len(images) != 1:
                raise InvalidRequest("image", "A mask requires one source image")
            raw.update(inpaint_image=images[0], inpaint_mask=mask)
        elif images:
            raw["reference_images"] = images
        return raw


class _Input(BaseModel):
    """Only forward user inputs. Processor outputs and trajectory state are private."""

    key: str | None = None
    prompt: str | None = None
    negative_prompt: str | None = None
    image_size: tuple[PositiveInt, PositiveInt] | None = None
    num_layers: NonNegativeInt | None = None
    guidance: FiniteFloat | None = None


async def read_body(request: web.Request) -> tuple[Any, dict[str, bytes], list[bytes]]:
    if request.content_type == "application/json":
        return await request.json(), {}, []
    if (
        request.path == "/v1/images/generations"
        or request.content_type != "multipart/form-data"
    ):
        raise web.HTTPUnsupportedMediaType()
    fields: dict[str, Any] = {}
    parts: dict[str, bytes] = {}
    images: list[bytes] = []
    for name, value in (await request.post()).items():
        if isinstance(value, web.FileField):
            data = await asyncio.to_thread(value.file.read)
            parts[name] = data
            if name in ("image", "image[]"):
                images.append(data)
        else:
            fields[name] = value
    if request.path == "/v1/fc2/generate":
        fields = json.loads(fields.get("request", parts.get("request", b"")))
    return fields, parts, images


def _image(value: Any, parts: dict[str, bytes], max_pixels: int) -> Tensor:
    if isinstance(value, dict):
        part = value.get("part")
        value = parts.get(part) if isinstance(part, str) else value.get("b64_json")
    if isinstance(value, str):
        value = base64.b64decode(value, validate=True)
    if not isinstance(value, bytes):
        raise InvalidRequest("image", "Expected base64 or an uploaded image part")
    with Image.open(io.BytesIO(value), formats=["PNG", "JPEG", "WEBP"]) as source:
        if source.width * source.height > max_pixels:
            raise InvalidRequest("image", "Image exceeds the pixel limit")
        if source.mode == "P" and "transparency" in source.info:
            source = source.convert("RGBA")
        return pil_to_tensor(source)


def decode_row(
    raw: Mapping[str, Any],
    parts: dict[str, bytes],
    *,
    alpha_mask: bool,
    max_pixels: int,
) -> Row:
    fields = _Input.model_validate(raw).model_dump(exclude_none=True)
    for key, value in raw.items():
        kind = FIELDS.get(key)
        if kind in ("images", "rows") and not isinstance(value, (list, tuple)):
            raise InvalidRequest(key, "Expected a list")
        if kind == "image":
            fields[key] = _image(value, parts, max_pixels)
        elif kind == "images":
            fields[key] = tuple(_image(item, parts, max_pixels) for item in value)
        elif kind == "rows":
            fields[key] = tuple(
                decode_row(tile, parts, alpha_mask=False, max_pixels=max_pixels)
                for tile in value
            )
    if alpha_mask:
        mask = fields["inpaint_mask"]
        if mask.shape[1] != 4 or mask.shape[2:] != fields["inpaint_image"].shape[2:]:
            raise InvalidRequest(
                "mask", "Expected a matching image with an alpha channel"
            )
        fields["inpaint_mask"] = 1 - mask[:, 3:4]
    return Row(fields)


def png(image: Tensor) -> str:
    buffer = io.BytesIO()
    tensor_to_pil(image).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def encode(images: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: [png(item) for item in value] if isinstance(value, tuple) else png(value)
        for name, value in images.items()
    }
