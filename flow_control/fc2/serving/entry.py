"""Serve native FC2 generation and the non-streaming OpenAI Images subset."""

import asyncio
import secrets
import time
from typing import Any, Literal, Self

from aiohttp import web
from PIL import Image
from pydantic import NonNegativeInt, PositiveInt, ValidationError, model_validator

from flow_control.fc2.data.cache.writer import payload
from flow_control.fc2.inference import Generation
from flow_control.fc2.inference.batch import reward_fields
from flow_control.fc2.observability.run import Run, observed
from flow_control.fc2.runtime import Config, Entry, Row, current, entry_registry, span
from flow_control.fc2.runtime.actors import check_bindings
from flow_control.utils.logging import get_logger

from .playground import mount
from .protocol import (
    ImagesRequest,
    InvalidRequest,
    NativeRequest,
    decode_row,
    encode,
    read_body,
)

logger = get_logger(__name__)


class Recipe(Config):
    generation: Generation
    defaults: dict[str, Any] = {}


class ImageModel(Config):
    """Quality to recipe name. Omitted quality selects the auto key."""

    generations: dict[str, str] = {}
    edits: dict[str, str] = {}
    inpaint: dict[str, str] = {}


@entry_registry.register("serve")
class Serve(Entry):
    """A single HTTP entry rank. Inline Generation requests assume trusted clients."""

    type: Literal["serve"] = "serve"
    host: str = "127.0.0.1"
    port: PositiveInt = 8000
    recipes: dict[str, Recipe] = {}
    models: dict[str, ImageModel] = {}
    default_model: str | None = None
    concurrency: PositiveInt = 4
    queue_size: NonNegativeInt = 16
    max_request_bytes: PositiveInt = 32 * 1024**2
    max_pixels: PositiveInt = 16 * 1024**2
    run: Run | None = None

    @model_validator(mode="after")
    def routes(self) -> Self:
        if self.default_model is not None and self.default_model not in self.models:
            raise ValueError(f"Unknown default model {self.default_model!r}")
        for model in self.models.values():
            for routes, task in (
                (model.generations, "t2i"),
                (model.edits, "tie"),
                (model.inpaint, "inpaint"),
            ):
                for name in routes.values():
                    recipe = self.recipes.get(name)
                    if (
                        not recipe
                        or getattr(recipe.generation.processor, "task", None) != task
                    ):
                        raise ValueError(f"Expected a {task} recipe named {name!r}")
        return self

    def resolve(self, body: NativeRequest) -> tuple[Generation, dict[str, Any]]:
        if (body.recipe is None) == (body.generation is None):
            raise InvalidRequest(
                "recipe", "Specify exactly one of recipe and generation"
            )
        if body.generation is not None:
            if "seed" in body.generation.model_fields_set:
                raise InvalidRequest("seed", "Specify seed on the request")
            check_bindings(body.generation, current().actors, "generation")
            generation, raw = body.generation, body.row
        else:
            if body.recipe is None or body.recipe not in self.recipes:
                raise InvalidRequest("recipe", f"Unknown recipe {body.recipe!r}")
            recipe = self.recipes[body.recipe]
            generation, raw = recipe.generation, recipe.defaults | body.row
        limit = getattr(generation.processor, "max_reference_images", 0)
        refs = raw.get("reference_images", ())
        if limit and isinstance(refs, (list, tuple)) and len(refs) > limit:
            raise InvalidRequest(
                "reference_images", f"Expected at most {limit} references"
            )
        return body.with_seed(generation), raw

    def images(
        self, body: ImagesRequest, images: list[bytes], mask: bytes | None
    ) -> NativeRequest:
        name = body.model if body.model is not None else self.default_model
        if name is None or name not in self.models:
            raise InvalidRequest("model", f"Unknown model {name!r}")
        model = self.models[name]
        routes = (
            model.inpaint
            if mask is not None
            else model.edits
            if images
            else model.generations
        )
        if body.quality not in routes:
            raise InvalidRequest(
                "quality", f"Quality {body.quality!r} unavailable for this operation"
            )
        return NativeRequest(
            recipe=routes[body.quality], n=body.n, row=body.row(images, mask)
        )

    @observed
    async def main(self) -> None:
        if current().world.entries.size != 1:
            raise ValueError("serve needs one entry rank. Set entry_ranks to [0].")
        runner = web.AppRunner(Server(self).application(), handler_cancellation=True)
        await runner.setup()
        try:
            await web.TCPSite(runner, self.host, self.port).start()
            logger.info("Serving FC2 on http://%s:%d", self.host, self.port)
            await asyncio.Future()
        finally:
            await runner.cleanup()


def _error(status: int, param: str | None, message: str) -> web.Response:
    kind = {429: "rate_limit_error", 500: "server_error"}.get(
        status, "invalid_request_error"
    )
    return web.json_response(
        {"error": {"message": message, "type": kind, "param": param}}, status=status
    )


class Server:
    """One event loop owns admission and the worker slots for all routes."""

    def __init__(self, config: Serve) -> None:
        self.config = config
        self.available = config.concurrency + config.queue_size
        self.slots = asyncio.Semaphore(config.concurrency)

    def application(self) -> web.Application:
        app = web.Application(client_max_size=self.config.max_request_bytes)
        mount(app, self.config)
        for route in ("fc2/generate", "images/generations", "images/edits"):
            app.router.add_post(f"/v1/{route}", self.handle)
        return app

    async def handle(self, request: web.Request) -> web.Response:
        route = request.path.rsplit("/", 1)[1]
        try:
            with span("http", route):
                return await self.respond(request, route)
        except Exception as error:
            # TaskGroups nest when an encoder prepares multiple conditions.
            while isinstance(error, ExceptionGroup):
                error = error.exceptions[0]
            if isinstance(error, InvalidRequest):
                return _error(error.status, error.param, str(error))
            if isinstance(error, ValidationError):
                issue = error.errors(include_input=False)[0]
                return _error(400, ".".join(map(str, issue["loc"])), issue["msg"])
            if isinstance(error, web.HTTPException):
                return _error(error.status, None, error.reason)
            if isinstance(
                error,
                (
                    ValueError,
                    Image.UnidentifiedImageError,
                    Image.DecompressionBombError,
                ),
            ):
                return _error(400, "row", str(error))
            logger.exception("Image generation failed")
            return _error(500, None, "Image generation failed")

    async def respond(self, request: web.Request, route: str) -> web.Response:
        fields, parts, images = await read_body(request)
        native = route == "generate"
        mask = parts.get("mask") if route == "edits" else None
        if native:
            body = NativeRequest.model_validate(fields)
        else:
            if route == "edits" and not images:
                raise InvalidRequest("image", "Upload image or image[]")
            body = self.config.images(
                ImagesRequest.model_validate(fields), images, mask
            )
        generation, raw = self.config.resolve(body)
        if body.n > self.available:
            raise InvalidRequest(
                "n", "Insufficient capacity for this many images", status=429
            )
        self.available -= body.n
        try:
            row = await asyncio.to_thread(
                decode_row,
                raw,
                parts,
                alpha_mask=mask is not None,
                max_pixels=self.config.max_pixels,
            )
            self.check(generation, row)
            async with asyncio.TaskGroup() as group:
                jobs = []
                for index in range(body.n):
                    key = row.get("key")
                    if key is None:
                        key = str(index)
                    elif body.n > 1:
                        key = f"{key}:{index}"
                    jobs.append(
                        group.create_task(self.sample(generation, row | {"key": key}))
                    )
            data = [job.result() for job in jobs]
            if native:
                result = {
                    "id": secrets.token_hex(16),
                    "seed": generation.seed,
                    "data": data,
                }
            else:
                result = {
                    "created": int(time.time()),
                    "data": [{"b64_json": item["clean_image"]} for item in data],
                }
            return await asyncio.to_thread(web.json_response, result)
        finally:
            self.available += body.n

    def check(self, generation: Generation, row: Row) -> None:
        processor = generation.processor
        sampling = generation.sampling
        sampling.dit.get().resolve(sampling.variant)
        if "image_size" in row:
            h, w = row["image_size"]
            if h * w > self.config.max_pixels:
                raise InvalidRequest("size", "Output exceeds the pixel limit")
            processor.preset.check_size((h, w))
        if "negative_prompt" in row and not processor.save_negative:
            raise InvalidRequest(
                "negative_prompt", "This processor does not use a negative prompt"
            )

    async def sample(self, generation: Generation, row: Row) -> dict[str, Any]:
        with span("queue"):
            await self.slots.acquire()
        try:
            prepared = row | await generation.processor.prepare_row(row)
            size = prepared["image_size"]
            if "image_size" in row and size != row["image_size"]:
                raise InvalidRequest("size", f"Processor produces {size[1]}x{size[0]}")
            if (
                size[0] * size[1] * (prepared.get("num_layers", 0) + 1)
                > self.config.max_pixels
            ):
                raise InvalidRequest("size", "Output exceeds the pixel limit")
            sample, decoded = await generation.draw(prepared)
            scored = await generation.score(sample)
            with span("encode"):
                images = await asyncio.to_thread(encode, await payload(decoded))
            return {
                "key": row["key"],
                "image_size": size,
                **images,
                **reward_fields(scored, generation.reward or ()),
            }
        finally:
            self.slots.release()
