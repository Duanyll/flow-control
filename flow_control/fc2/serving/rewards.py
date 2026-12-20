"""Reward server: `RewardModel` actors behind the HTTP protocol of FC1's
`flow-control reward-server`, so FC1's `remote` scorer can use them.

- `GET /info`: `{name: {"labels": [...], "weights": [...], "fields": [...]}}`
- `POST /score/{name}`: a `torch.save`'d list of rows (loaded with
  `weights_only=True`) -> the `torch.save`'d `[N, C]` raw scores.

Each row is one `actor.score` call, so rows of concurrent requests share the
actor's batches, and an actor awake on another rank answers through RPC. The
entry leader serves; other entries return at once and their ranks go on hosting
actors. A row must carry every field its actor reads; a failing request answers
500 with the error and the server goes on. An exception inside `score_batch`
ends the job like any device method failure.

```jsonc
{
  "actors": {"bright": {"type": "brightness"}},
  "entry": {
    "type": "reward_server",
    "scorers": {"brightness": "bright"}  // the clients' scorer name -> an actor
    // "host": "0.0.0.0", "port": 8001, "stop_after_seconds": null
  }
}
```
"""

import asyncio
import io
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import torch
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route
from torch import Tensor

from flow_control.fc2.rewards.base import RewardModel
from flow_control.fc2.runtime import ActorName, Row, current, entry_registry, host
from flow_control.utils.logging import get_logger

from .http import HttpEntry

logger = get_logger(__name__)


@entry_registry.register("reward_server")
class RewardServer(HttpEntry):
    type: Literal["reward_server"] = "reward_server"
    port: int = 8001
    scorers: dict[str, ActorName[RewardModel]]
    """Reward model actors by the name clients ask for (FC1 `RemoteScorer.scorer`)."""

    def info(self) -> dict[str, dict[str, list[Any]]]:
        """The body of `GET /info`."""
        return {
            name: {
                "labels": list(actor.labels),
                "weights": list(actor.weights),
                "fields": sorted(actor.fields),
            }
            for name, binding in self.scorers.items()
            for actor in (binding.get(),)
        }

    async def score(self, name: str, rows: Sequence[Mapping[str, Any]]) -> Tensor:
        """Raw `[N, C]` scores of `rows` on the host."""
        actor = self.scorers[name].get()
        checked = [Row(row) for row in rows]
        for index, row in enumerate(checked):
            if missing := actor.fields - row.keys():
                raise ValueError(
                    f"Row {index} lacks {sorted(missing)}; {name} reads "
                    f"{sorted(actor.fields)}"
                )
        scores = await asyncio.gather(*(actor.score(row) for row in checked))
        return await host(torch.stack(scores))

    async def main(self) -> None:
        if current().world.entries.rank:
            return  # One server per job.
        info = self.info()

        async def get_info(request: Request) -> Response:
            return JSONResponse(info)

        async def post_score(request: Request) -> Response:
            name = request.path_params["name"]
            if name not in self.scorers:
                return PlainTextResponse(
                    f"This server hosts no scorer {name!r}; it hosts "
                    f"{sorted(self.scorers)}.",
                    404,
                )
            try:
                rows = await asyncio.to_thread(_load, await request.body())
                scores = await self.score(name, rows)
            except Exception as error:
                logger.warning(f"Scoring with {name} failed: {error!r}")
                return PlainTextResponse(f"Scoring with {name} failed: {error!r}", 500)
            buffer = io.BytesIO()
            torch.save(scores, buffer)
            return Response(buffer.getvalue(), media_type="application/octet-stream")

        logger.info(f"Hosting reward models {sorted(self.scorers)}")
        await self.serve(
            [
                Route("/info", get_info, methods=["GET"]),
                Route("/score/{name}", post_score, methods=["POST"]),
            ]
        )


def _load(body: bytes) -> Any:
    return torch.load(io.BytesIO(body), map_location="cpu", weights_only=True)


if __name__ == "__main__":
    # Starts a server: run it inside a Slurm job, never on a login or service node.
    import socket
    import time

    import aiohttp
    from rich import print

    from flow_control.fc2 import register_builtins
    from flow_control.fc2.runtime import Runtime, actor_registry

    register_builtins()
    # Run as a script, this file is a second copy of the module the package
    # imported. Subclass the registered classes.
    from flow_control.fc2.serving import rewards as package

    batches: list[int] = []

    @actor_registry.register("_slow_pair")
    class _SlowPair(RewardModel):
        """`[v, 2v]` of a row's `value`, slowly, so that requests pile up."""

        type: Literal["_slow_pair"] = "_slow_pair"

        @property
        def fields(self) -> frozenset[str]:
            return frozenset({"value"})

        @property
        def labels(self) -> tuple[str, ...]:
            return ("value", "double")

        @property
        def weights(self) -> tuple[float, ...]:
            return (1.0, 0.0)

        def score_batch(self, rows: list[Row]) -> list[Tensor]:
            assert all(set(row) == {"value"} for row in rows), rows
            batches.append(len(rows))
            time.sleep(0.6)
            return [torch.stack([row["value"], 2 * row["value"]]) for row in rows]

    def encode(rows: list[dict[str, Any]]) -> bytes:
        buffer = io.BytesIO()
        torch.save(rows, buffer)
        return buffer.getvalue()

    class _Check(package.RewardServer):
        host: str = "127.0.0.1"

        async def main(self) -> None:
            serving = asyncio.create_task(super().main())
            url = f"http://127.0.0.1:{self.port}"
            async with aiohttp.ClientSession() as session:
                while True:
                    try:
                        async with session.get(f"{url}/info") as response:
                            info = await response.json()
                            break
                    except aiohttp.ClientConnectorError:
                        await asyncio.sleep(0.05)
                assert info == {
                    "pair": {
                        "labels": ["value", "double"],
                        "weights": [1.0, 0.0],
                        "fields": ["value"],
                    },
                    "bright": {
                        "labels": ["score"],
                        "weights": [1.0],
                        "fields": ["clean_image"],
                    },
                }, info

                async def score(name: str, rows: list[dict[str, Any]]) -> Tensor:
                    async with session.post(
                        f"{url}/score/{name}", data=encode(rows)
                    ) as response:
                        assert response.status == 200, await response.text()
                        return torch.load(
                            io.BytesIO(await response.read()), weights_only=True
                        )

                # The first request has the device to itself; the two sent
                # while its batch runs share the next one.
                value = torch.tensor
                first = asyncio.create_task(score("pair", [{"value": value(1.0)}]))
                await asyncio.sleep(0.2)
                rest = await asyncio.gather(
                    score("pair", [{"value": value(2.0)}]),
                    score("pair", [{"value": value(3.0), "extra": "dropped"}]),
                )
                scores = torch.cat([await first, *rest])
                assert torch.equal(scores, torch.tensor([[1, 2], [2, 4], [3, 6.0]]))
                assert batches == [1, 2], batches

                images = [torch.rand(1, 3, 8 * k, 4 * k) for k in (1, 2)]
                bright = await score("bright", [{"clean_image": i} for i in images])
                assert bright.shape == (2, 1)
                assert torch.allclose(
                    bright[:, 0], torch.stack([i.mean() for i in images])
                )

                for name, rows, status, text in [
                    ("pair", [{"other": value(1.0)}], 500, "lacks ['value']"),
                    ("nope", [], 404, "it hosts ['bright', 'pair']"),
                ]:
                    async with session.post(
                        f"{url}/score/{name}", data=encode(rows)
                    ) as response:
                        assert response.status == status, response.status
                        assert text in await response.text()
                assert torch.equal(
                    await score("pair", [{"value": value(4.0)}]), value([[4, 8.0]])
                )
                async with session.post(f"{url}/shutdown") as response:
                    assert response.status == 200
            await serving

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    Runtime.model_validate(
        {
            "device": "cpu",
            "actors": {"pair": _SlowPair(), "bright": {"type": "brightness"}},
            "entry": _Check(port=port, scorers={"pair": "pair", "bright": "bright"}),
        }
    ).run()
    print("[green]reward server: info, shared batches, failures, shutdown[/green]")
