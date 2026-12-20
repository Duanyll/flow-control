"""HTTP entries: an ASGI app on the runtime's loop, stopped through its own route."""

import asyncio
import socket
import subprocess
from abc import ABC
from collections.abc import Generator, Sequence
from contextlib import contextmanager

import uvicorn
from pydantic import PositiveFloat
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response
from starlette.routing import BaseRoute, Route

from flow_control.fc2.runtime import Entry
from flow_control.utils.logging import get_logger

logger = get_logger(__name__)


class _Server(uvicorn.Server):
    @contextmanager
    def capture_signals(self) -> Generator[None]:
        # The launcher's signals keep their default meaning. An entry stops
        # through `POST /shutdown` or `stop_after_seconds`.
        yield


class HttpEntry(Entry, ABC):
    """An entry that answers HTTP requests until it is told to stop.

    Request handlers run on the runtime's loop, as children of `main`: they see
    `current()` and await actors like any other coroutine of the entry program.
    """

    host: str = "0.0.0.0"
    port: int
    """0 picks a free port; the log names the one bound."""
    stop_after_seconds: PositiveFloat | None = None
    """Stop this long after the server starts, as `POST /shutdown` does."""

    async def serve(self, routes: Sequence[BaseRoute]) -> None:
        """Answer `routes`, `Mount`s of other ASGI apps included, until stopped.

        `POST /shutdown` and `stop_after_seconds` set one event. The server then
        closes its listener, lets the requests in flight finish and returns.
        """
        stop = asyncio.Event()

        async def shutdown(request: Request) -> Response:
            stop.set()
            return PlainTextResponse("Stopping\n")

        app = Starlette(
            routes=[*routes, Route("/shutdown", shutdown, methods=["POST"])]
        )
        family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
        # Bind here: a taken port raises in `main` instead of exiting the process.
        listener = socket.create_server((self.host, self.port), family=family)
        port = listener.getsockname()[1]
        server = _Server(uvicorn.Config(app))

        async def watch() -> None:
            await stop.wait()
            logger.info(f"Stopping the server on port {port}")
            server.should_exit = True

        watcher = asyncio.create_task(watch())
        timer = None
        try:
            await asyncio.to_thread(log_addresses, self.host, port)
            if self.stop_after_seconds is not None:
                loop = asyncio.get_running_loop()
                timer = loop.call_later(self.stop_after_seconds, stop.set)
            await server.serve(sockets=[listener])
        finally:
            watcher.cancel()
            if timer is not None:
                timer.cancel()
            listener.close()


def log_addresses(host: str, port: int) -> None:
    """Blocking. Name the node and its addresses, so Slurm users know where to connect."""
    logger.info(f"Serving on http://{host}:{port}")
    try:
        ips = subprocess.check_output(["hostname", "-I"], text=True, timeout=5).split()
    except (subprocess.SubprocessError, OSError) as error:
        logger.warning(f"Could not resolve node IPs via `hostname -I`: {error}")
        ips = []
    logger.info(f"Serving node hostname: {socket.gethostname()}")
    if ips:
        logger.info(f"Reachable at: {', '.join(f'{ip}:{port}' for ip in ips)}")


if __name__ == "__main__":
    # Starts servers: run it inside a Slurm job, never on a login or service node.
    import time

    import aiohttp
    from rich import print

    from flow_control.fc2.runtime import Runtime, current

    def free_port() -> int:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    async def rank(request: Request) -> Response:
        return PlainTextResponse(str(current().world.rank))

    async def slow(request: Request) -> Response:
        await asyncio.sleep(0.5)
        return PlainTextResponse("finished")

    class _Probe(HttpEntry):
        host: str = "127.0.0.1"

        async def main(self) -> float:
            started = time.monotonic()
            serving = asyncio.create_task(
                self.serve([Route("/rank", rank), Route("/slow", slow)])
            )
            if self.stop_after_seconds is not None:
                await serving
                return time.monotonic() - started
            url = f"http://127.0.0.1:{self.port}"
            async with aiohttp.ClientSession() as session:
                while True:
                    try:
                        async with session.get(f"{url}/rank") as response:
                            # The handler ran on the runtime's loop.
                            assert await response.text() == "0"
                            break
                    except aiohttp.ClientConnectorError:
                        await asyncio.sleep(0.05)

                async def fetch_slow() -> str:
                    async with session.get(f"{url}/slow") as response:
                        return await response.text()

                in_flight = asyncio.create_task(fetch_slow())
                await asyncio.sleep(0.1)
                async with session.post(f"{url}/shutdown") as response:
                    assert response.status == 200, response.status
                assert await in_flight == "finished"
            await serving
            try:
                async with aiohttp.ClientSession() as session:
                    await session.get(f"{url}/rank")
            except aiohttp.ClientConnectorError:
                pass
            else:
                raise AssertionError("a stopped server must refuse connections")
            return time.monotonic() - started

    elapsed = Runtime(entry=_Probe(port=free_port()), device="cpu").run()
    print(f"POST /shutdown let the request in flight finish ({elapsed:.2f}s)")
    elapsed = Runtime(
        entry=_Probe(port=free_port(), stop_after_seconds=0.3), device="cpu"
    ).run()
    assert 0.3 <= elapsed < 2, elapsed
    print(f"stop_after_seconds=0.3 stopped the server after {elapsed:.2f}s")
    print("[green]serving.http: handlers on the runtime loop, both stop paths[/green]")
