"""OpenAI-compatible chat on the caller's loop, with optional server ownership."""

import asyncio
import os
import subprocess
from typing import Any, Literal

import aiohttp
import torch
from pydantic import NonNegativeFloat, PositiveFloat, PositiveInt, PrivateAttr
from torch import Tensor

from flow_control.fc2.runtime import Actor, Config, actor_registry, current, host

from .messages import png_url
from .server import VllmServer, socket_path


class ChatOptions(Config, extra="allow"):
    """Per-request generation parameters, including provider extensions."""

    max_tokens: PositiveInt | None = None
    temperature: NonNegativeFloat | None = None
    stream: Literal[False] = False


@actor_registry.register("llm")
class LLMClient(Actor):
    type: Literal["llm"] = "llm"
    model: str
    endpoint: str | VllmServer
    api_key_env: str | None = None
    timeout: PositiveFloat = 120
    max_concurrency: PositiveInt = 64

    _process: subprocess.Popen | None = PrivateAttr(default=None)
    _sleeping: bool = PrivateAttr(default=False)
    _limits: dict[int, asyncio.Semaphore] = PrivateAttr(default_factory=dict)
    _sessions: dict[int, aiohttp.ClientSession] = PrivateAttr(default_factory=dict)

    def load(self) -> None:
        if isinstance(self.endpoint, str):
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
        self._limits.pop(rank)
        await self._sessions.pop(rank).close()

    def _http(self, rank: int) -> aiohttp.ClientSession:
        rt = current()
        if rank not in self._sessions:
            headers = {}
            if self.api_key_env:
                headers["Authorization"] = f"Bearer {os.environ[self.api_key_env]}"
            connector = (
                aiohttp.TCPConnector(limit=self.max_concurrency)
                if isinstance(self.endpoint, str)
                else aiohttp.UnixConnector(
                    path=str(socket_path(self.name, rank)), limit=self.max_concurrency
                )
            )
            self._limits[rank] = asyncio.Semaphore(self.max_concurrency)
            self._sessions[rank] = aiohttp.ClientSession(
                connector=connector,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=self.timeout),
            )
            rt.resources.push_async_callback(self._disconnect, rank)
        return self._sessions[rank]

    async def image_url(self, image: Tensor) -> str:
        """An image part for this model: `[1, C, H, W]` in `[0, 1]` on any device."""
        return await asyncio.to_thread(png_url, await host(image))

    async def chat_completion(
        self, messages: list[dict[str, Any]], options: ChatOptions | None = None
    ) -> dict[str, Any]:
        """Return the complete response, including usage and optional log probabilities."""
        base = (
            self.endpoint.rstrip("/")
            if isinstance(self.endpoint, str)
            else "http://localhost/v1"
        )
        payload = (options or ChatOptions()).model_dump(mode="json", exclude_none=True)
        payload.update(model=self.model, messages=messages)
        rt = current()
        if isinstance(self.endpoint, str):
            rt.targets(self)
            rank = rt.world.rank
        else:
            rank = rt.destination(self)
        session = self._http(rank)
        # Limit requests before aiohttp encodes both images into a JSON body.
        async with self._limits[rank]:
            ranks = rt.targets(self)
            if isinstance(self.endpoint, VllmServer) and rank not in ranks:
                raise RuntimeError(
                    f"Server {self.name!r} is no longer active on rank {rank}"
                )
            async with session.post(
                f"{base}/chat/completions", json=payload
            ) as response:
                if response.status >= 400:
                    detail = (await response.text())[:512]
                    raise RuntimeError(
                        f"{self.name} chat completion HTTP {response.status}: {detail}"
                    )
                return await response.json()
