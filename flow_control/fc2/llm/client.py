"""OpenAI-compatible chat on the caller's loop, with optional server ownership."""

import asyncio
import json
import os
import random
import subprocess
import time
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Self

import aiohttp
import torch
from pydantic import (
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    PrivateAttr,
    model_validator,
)
from torch import Tensor

from flow_control.fc2.runtime import Actor, Config, actor_registry, current, host
from flow_control.utils.logging import get_logger
from flow_control.utils.resize import resize_to_multiple_of
from flow_control.utils.tensor import BlendBackground, remove_alpha_channel

from .messages import png_url
from .server import VllmServer, socket_path

logger = get_logger(__name__)

MAX_TOKENS = 2048
"""Sent when neither the call nor the actor sets `max_tokens`."""


class ChatOptions(Config, extra="allow"):
    """Generation parameters of a request, including provider extensions such as
    `top_p` or `chat_template_kwargs`. None, or an absent extension, takes the
    actor's value."""

    max_tokens: PositiveInt | None = None
    temperature: NonNegativeFloat | None = None
    enable_thinking: bool | None = None
    """Sets `chat_template_kwargs.enable_thinking` unless that already has one."""
    stream: Literal[False] = Field(default=False, exclude=True)

    def over(self, base: "ChatOptions") -> "ChatOptions":
        """These options, with `base` supplying every one they leave unset."""
        return ChatOptions.model_validate(
            base.model_dump(exclude_none=True) | self.model_dump(exclude_none=True)
        )

    def payload(self, model: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        body = self.model_dump(
            mode="json", exclude_none=True, exclude={"enable_thinking"}
        )
        body.setdefault("max_tokens", MAX_TOKENS)
        if self.enable_thinking is not None:
            template = body.get("chat_template_kwargs") or {}
            body["chat_template_kwargs"] = {
                "enable_thinking": self.enable_thinking,
                **template,
            }
        return body | {"model": model, "messages": messages}


def _capacity_delay(status: int, retry_after: str | None, body: str) -> float | None:
    """Seconds a gateway asks to wait when it has no capacity, else None."""
    if status not in (429, 503) or retry_after is None:
        return None
    try:
        error = json.loads(body).get("error") or {}
    except (AttributeError, json.JSONDecodeError):
        return None
    if error.get("type") != "capacity" or error.get("code") != "capacity_unavailable":
        return None
    try:
        return max(0.5, float(retry_after))
    except ValueError:
        return 5.0


def _retryable(status: int) -> bool:
    return status in (408, 409, 425, 429) or 500 <= status < 600


@dataclass(slots=True)
class _Pool:
    """One rank's connections to one server, or to every URL of a list."""

    session: aiohttp.ClientSession
    limit: asyncio.Semaphore
    discovery: asyncio.Lock


@actor_registry.register("llm")
class LLMClient(Actor):
    type: Literal["llm"] = "llm"
    model: str = "auto"
    """`auto` asks `GET /models` once per rank and takes the first id."""
    endpoint: str | Annotated[tuple[str, ...], Field(min_length=1)] | VllmServer
    """A base URL, several URLs serving the same model taken in turn, or a
    managed server."""
    api_key_env: str | None = None
    options: ChatOptions = ChatOptions()
    """Defaults of every request. A call's options override them one by one."""
    timeout: PositiveFloat = 120
    """Seconds per attempt."""
    retries: NonNegativeInt = 2
    """Retries after connection errors and retryable HTTP statuses."""
    capacity_wait_timeout: NonNegativeFloat = 30 * 60
    """Seconds a request may wait through a gateway's capacity 429 and 503
    answers, which count against no retry budget."""
    max_concurrency: PositiveInt = 64

    blend_background: BlendBackground = "auto"
    image_multiple_of: PositiveInt = 16
    image_max_pixels: NonNegativeInt = 1024 * 1024
    """Larger images shrink to about this many pixels; smaller ones keep their
    size. Both snap to `image_multiple_of`."""

    _process: subprocess.Popen | None = PrivateAttr(default=None)
    _sleeping: bool = PrivateAttr(default=False)
    _pools: dict[int, _Pool] = PrivateAttr(default_factory=dict)
    _served: str | None = PrivateAttr(default=None)
    _turn: int | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _managed_model(self) -> Self:
        if isinstance(self.endpoint, VllmServer) and self.model == "auto":
            raise ValueError("A managed vLLM server needs a model id, not 'auto'")
        return self

    def load(self) -> None:
        if not isinstance(self.endpoint, VllmServer):
            return
        rt = current()
        if rt.world.size != int(os.environ.get("LOCAL_WORLD_SIZE", "1")):
            raise ValueError(
                "Managed vLLM uses a node-local socket. For multiple nodes use an HTTP endpoint."
            )
        path = socket_path(self.name, current().world.rank)
        torch.cuda.empty_cache()
        self._process = self.endpoint.start(path, self.model, self.device)
        self.endpoint.wait_ready(path, self._process)

    def sleep(self) -> None:
        if isinstance(self.endpoint, VllmServer) and self.endpoint.sleep_mode:
            self.endpoint.change(
                socket_path(self.name, current().world.rank), sleep=True
            )
            self._sleeping = True

    def wake(self, use: str) -> None:
        if self._sleeping:
            assert isinstance(self.endpoint, VllmServer)
            torch.cuda.empty_cache()
            self.endpoint.change(
                socket_path(self.name, current().world.rank), sleep=False
            )
            self._sleeping = False

    def close(self) -> None:
        if self._process is not None:
            assert isinstance(self.endpoint, VllmServer)
            self.endpoint.stop(
                socket_path(self.name, current().world.rank), self._process
            )
            self._process = None
            self._sleeping = False

    async def _disconnect(self, rank: int) -> None:
        await self._pools.pop(rank).session.close()

    def _pool(self, rank: int) -> _Pool:
        if rank not in self._pools:
            headers = {}
            if self.api_key_env:
                headers["Authorization"] = f"Bearer {os.environ[self.api_key_env]}"
            connector = (
                aiohttp.UnixConnector(
                    path=str(socket_path(self.name, rank)), limit=self.max_concurrency
                )
                if isinstance(self.endpoint, VllmServer)
                else aiohttp.TCPConnector(limit=self.max_concurrency)
            )
            session = aiohttp.ClientSession(
                connector=connector,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=self.timeout),
            )
            self._pools[rank] = _Pool(
                session, asyncio.Semaphore(self.max_concurrency), asyncio.Lock()
            )
            current().resources.push_async_callback(self._disconnect, rank)
        return self._pools[rank]

    def _route(self) -> int:
        """The rank whose server takes the call: the caller's for URLs."""
        rt = current()
        if isinstance(self.endpoint, VllmServer):
            return rt.destination(self)
        return rt.world.rank

    def _check(self, rank: int) -> None:
        """Before every attempt: the actor is placed, and a managed server is
        still awake on `rank`."""
        ranks = current().targets(self)
        if isinstance(self.endpoint, VllmServer) and rank not in ranks:
            raise RuntimeError(
                f"Server {self.name!r} is no longer active on rank {rank}"
            )

    def _base(self) -> str:
        """The next base URL; a list is taken in turn from this rank's position."""
        if isinstance(self.endpoint, VllmServer):
            return "http://localhost/v1"
        if isinstance(self.endpoint, str):
            return self.endpoint.rstrip("/")
        if self._turn is None:
            self._turn = current().world.rank
        url = self.endpoint[self._turn % len(self.endpoint)]
        self._turn += 1
        return url.rstrip("/")

    async def _send(self, rank: int, method: str, url: str, **kwargs: Any) -> Any:
        """The JSON reply, after retrying connection errors and retryable
        statuses with jittered exponential backoff and waiting out capacity."""
        errors, backoff = 0, 1.0
        deadline = time.monotonic() + self.capacity_wait_timeout
        session = self._pools[rank].session
        while True:
            self._check(rank)
            try:
                async with session.request(method, url, **kwargs) as response:
                    if response.status < 400:
                        return await response.json()
                    body = await response.text()
                    wait = _capacity_delay(
                        response.status, response.headers.get("Retry-After"), body
                    )
                    if wait is None:
                        raise aiohttp.ClientResponseError(
                            response.request_info,
                            response.history,
                            status=response.status,
                            message=f"{self.name}: {response.reason}: {body[:500]}",
                            headers=response.headers,
                        )
            except (
                aiohttp.ClientResponseError,
                aiohttp.ClientConnectionError,
                aiohttp.ClientPayloadError,
                TimeoutError,
            ) as error:
                if isinstance(error, aiohttp.ClientResponseError) and not _retryable(
                    error.status
                ):
                    raise
                errors += 1
                if errors > self.retries:
                    raise
                await asyncio.sleep(backoff * (0.5 + random.random()))
                backoff = min(30.0, backoff * 2)
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"{url} still had no capacity after {self.capacity_wait_timeout:.0f}s"
                )
            wait = min(wait * (0.5 + random.random()), remaining)
            logger.info(f"{url} has no capacity; retrying in {wait:.1f}s")
            await asyncio.sleep(wait)

    async def _model(self, rank: int) -> str:
        if self.model != "auto":
            return self.model
        async with self._pools[rank].discovery:
            served = self._served
            if served is None:
                url = f"{self._base()}/models"
                models = (await self._send(rank, "GET", url)).get("data") or []
                if not models:
                    raise ValueError(f"{url} lists no model")
                served = self._served = models[0]["id"]
                logger.info(f"{self.name} serves {served}")
                if len(models) > 1:
                    logger.warning(
                        f"{url} lists {len(models)} models; {self.name} uses the first"
                    )
            return served

    async def image_url(self, image: Tensor) -> str:
        """A PNG data URL of a `[1, C, H, W]` image in `[0, 1]`, RGB or RGBA, on
        any device: alpha blended over `blend_background`, sized by
        `image_max_pixels` and `image_multiple_of`."""
        return await asyncio.to_thread(self._encode, await host(image))

    def _encode(self, image: Tensor) -> str:
        image = remove_alpha_channel(image, blend_background=self.blend_background)
        image = resize_to_multiple_of(
            image,
            self.image_multiple_of,
            pixels=self.image_max_pixels,
            no_upscale=True,
        )
        return png_url(image)

    async def chat_completion(
        self, messages: list[dict[str, Any]], options: ChatOptions | None = None
    ) -> dict[str, Any]:
        """Return the complete response, including usage and optional log probabilities."""
        rank = self._route()
        pool = self._pool(rank)
        # Limit requests before aiohttp encodes the images into a JSON body.
        async with pool.limit:
            model = await self._model(rank)
            payload = (
                (options or ChatOptions()).over(self.options).payload(model, messages)
            )
            return await self._send(
                rank, "POST", f"{self._base()}/chat/completions", json=payload
            )


if __name__ == "__main__":
    import base64
    import io
    import socket
    import threading

    from aiohttp import web
    from PIL import Image
    from rich import print

    # Run as a script, this file is a second copy of the module the package
    # imported. Use the package's classes.
    from flow_control.fc2.llm import ChatOptions as Options
    from flow_control.fc2.llm import LLMClient as Client
    from flow_control.fc2.llm.messages import messages, reply
    from flow_control.fc2.runtime import ActorName, Entry, Runtime

    hits: list[str] = []
    bodies: list[dict[str, Any]] = []

    async def models(request: web.Request) -> web.Response:
        hits.append("models")
        await asyncio.sleep(0.05)  # concurrent first calls wait for this one
        return web.json_response({"data": [{"id": "served"}, {"id": "other"}]})

    async def chat(request: web.Request) -> web.Response:
        name = request.match_info["name"]
        hits.append(name)
        if hits.count(name) == 1 and name == "a":
            error = {"error": {"type": "capacity", "code": "capacity_unavailable"}}
            return web.json_response(error, status=429, headers={"Retry-After": "0"})
        if hits.count(name) == 1:
            return web.Response(status=503)
        bodies.append(await request.json())
        message = {"content": f"<think>plan</think>\n {name} "}
        return web.json_response({"choices": [{"message": message}]})

    # The server runs on its own loop in a thread, beside the runtime's loop.
    server_loop = asyncio.new_event_loop()
    app = web.Application()
    app.router.add_get("/a/v1/models", models)
    app.router.add_post("/{name}/v1/chat/completions", chat)
    runner = web.AppRunner(app)
    server_loop.run_until_complete(runner.setup())
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    base = f"http://127.0.0.1:{sock.getsockname()[1]}"
    server_loop.run_until_complete(web.SockSite(runner, sock).start())
    threading.Thread(target=server_loop.run_forever, daemon=True).start()

    class _Check(Entry):
        llm: ActorName[Client]

        async def main(self) -> None:
            llm = self.llm.get()
            calls = [
                llm.chat_completion(messages("hi"), Options(max_tokens=8))
                for _ in range(4)
            ]
            texts = sorted(reply(result) for result in await asyncio.gather(*calls))
            # Discovery took a once, the calls alternate b, a, b, a; a waited
            # out a capacity answer and b retried a 503.
            assert texts == ["a", "a", "b", "b"], texts
            assert sorted(hits) == ["a"] * 3 + ["b"] * 3 + ["models"], hits
            assert all(body["model"] == "served" for body in bodies), bodies
            assert all(body["max_tokens"] == 8 for body in bodies), bodies
            assert bodies[0]["chat_template_kwargs"] == {
                "enable_thinking": False,
                "x": 1,
            }, bodies[0]

            url = await llm.image_url(torch.rand(1, 4, 37, 53))
            image = Image.open(io.BytesIO(base64.b64decode(url.split(",")[1])))
            assert (image.mode, image.size) == ("RGB", (48, 32)), image

            async with current().placement("off"):
                try:
                    await llm.chat_completion(messages("hi"))
                except RuntimeError as error:
                    assert "not ready" in str(error), error
                else:
                    raise AssertionError("A call outside the placement must raise")

    client = Client(
        endpoint=(f"{base}/a/v1", f"{base}/b/v1"),
        options=Options(enable_thinking=False, chat_template_kwargs={"x": 1}),
    )
    Runtime(
        actors={"llm": client},
        entry=_Check(llm="llm"),
        device="cpu",
        placements={"off": {}},
    ).run()
    server_loop.call_soon_threadsafe(server_loop.stop)
    print("[green]llm client: discovery, rotation, retries, options, images[/green]")
