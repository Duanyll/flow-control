"""Static playground and the public part of a running deployment."""

from pathlib import Path
from typing import TYPE_CHECKING, Any

from aiohttp import web

from flow_control.fc2.data.attachments import FIELDS
from flow_control.fc2.models import DiT
from flow_control.fc2.runtime import current

from .protocol import ImagesRequest, NativeRequest, _Input

if TYPE_CHECKING:
    from .entry import Serve

STATIC = Path(__file__).with_name("static")


def deployment(config: "Serve") -> dict[str, Any]:
    """Expose request defaults, never the runtime, loaders or client credentials."""
    rt = current()
    actors = {}
    for name, actor in rt.actors.items():
        info = actor.model_dump(
            mode="json", include={"type", "micro_batch_size", "guidance"}
        )
        if isinstance(actor, DiT):
            info["variants"] = sorted({"base", "default", *actor.variants})
        actors[name] = info
    return {
        **config.model_dump(
            mode="json",
            include={
                "models",
                "default_model",
                "concurrency",
                "queue_size",
                "max_pixels",
                "max_request_bytes",
            },
        ),
        "device": rt.world.device.type,
        "world_size": rt.world.size,
        "actors": actors,
        "image_defaults": ImagesRequest(prompt="").model_dump(
            exclude={"prompt", "model", "user"}
        ),
        "recipes": {
            name: {
                "defaults": recipe.defaults,
                "generation": recipe.generation.model_dump(
                    mode="json", exclude={"seed"}
                ),
                "template": recipe.generation.model_dump(
                    mode="json", exclude={"seed"}, exclude_unset=True
                ),
            }
            for name, recipe in config.recipes.items()
        },
    }


def request_schema(config: "Serve") -> dict[str, Any]:
    """Augment the Pydantic schema with multipart references and the HTTP envelope."""
    NativeRequest.model_rebuild(force=True)
    schema = NativeRequest.model_json_schema()
    props = schema["properties"]
    if config.recipes:
        props["recipe"] = {"enum": list(config.recipes)}
    schema["oneOf"] = [{"required": ["recipe"]}, {"required": ["generation"]}]
    defs = schema["$defs"]
    defs["Generation"]["properties"].pop("seed")
    props["generation"] = {"$ref": "#/$defs/Generation"}
    defs["ImageInput"] = {
        "anyOf": [
            {"type": "string", "description": "Base64 image bytes"},
            {
                "type": "object",
                "required": ["part"],
                "properties": {"part": {"type": "string"}},
            },
            {
                "type": "object",
                "required": ["b64_json"],
                "properties": {"b64_json": {"type": "string"}},
            },
        ]
    }
    row = defs["InputRow"] = _Input.model_json_schema()
    props["row"] = {"$ref": "#/$defs/InputRow"}
    image = {"$ref": "#/$defs/ImageInput"}
    for field, kind in FIELDS.items():
        if kind == "image":
            row["properties"][field] = image
        elif kind in ("rows", "images"):
            row["properties"][field] = {
                "type": "array",
                "items": props["row"] if kind == "rows" else image,
            }
    return schema


def mount(app: web.Application, config: "Serve") -> None:
    # Immutable for the lifetime of this deployment. Generate the schema once
    # after all task, sampler and plugin registrations have completed.
    info = deployment(config)
    schema = request_schema(config)

    async def index(request: web.Request) -> web.FileResponse:
        return web.FileResponse(STATIC / "index.html")

    async def describe(request: web.Request) -> web.Response:
        return web.json_response(info)

    async def describe_request(request: web.Request) -> web.Response:
        return web.json_response(schema)

    app.router.add_get("/", index)
    app.router.add_static("/static", STATIC)
    app.router.add_get("/v1/fc2/deployment", describe)
    app.router.add_get("/v1/fc2/schema", describe_request)
