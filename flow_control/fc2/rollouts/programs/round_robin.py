"""Pairwise win rate and optional pointwise rewards for each candidate."""

import asyncio
from typing import Annotated, Literal

from pydantic import Field

from flow_control.fc2.processors import BaseProcessor
from flow_control.fc2.rewards import Judge
from flow_control.fc2.runtime import Row

from ..base import rollout_registry, rollout_seed
from ..pairwise import schedule, win_rates
from .candidates import CandidateRolloutProgram, decoded


@rollout_registry.register("round_robin")
class RoundRobinRolloutProgram(CandidateRolloutProgram):
    """Pref-GRPO: the judge compares a prompt's candidates in pairs, and each
    candidate's win rate is the component `round_robin`, ahead of the scorers
    of `reward`. The schedule is seeded per step and prompt."""

    type: Literal["round_robin"] = "round_robin"
    candidates: Annotated[int, Field(ge=2)] = 2
    judge: Judge
    """P(a over b) of two candidates of one prompt."""
    swap_orders: bool = True
    """Ask each pair in both orders to cancel a position bias. False halves the
    requests, for an order-invariant judge."""
    opponents: Annotated[int, Field(ge=2, multiple_of=2)] | None = None
    """Opponents per candidate on a seeded cycle. None (or at least
    `candidates - 1`): every pair."""
    weight: float = 1.0
    """Weight of the win-rate component."""

    @property
    def labels(self) -> tuple[str, ...]:
        return ("round_robin", *super().labels)

    @property
    def weights(self) -> tuple[float, ...]:
        return (self.weight, *super().weights)

    async def evaluate(
        self, draws: list[asyncio.Task[Row]], processor: BaseProcessor, seed: int
    ) -> list[Row]:
        async def view(draw: asyncio.Task[Row]) -> Row:
            return await decoded(await draw, processor)

        async def score_one(
            image: asyncio.Task[Row],
        ) -> tuple[tuple[float, ...], tuple[float, ...]]:
            return await self.score(await image)

        games = schedule(len(draws), self.opponents, rollout_seed(seed, "pairwise"))
        async with asyncio.TaskGroup() as tasks:
            images = [tasks.create_task(view(draw)) for draw in draws]
            scores = [tasks.create_task(score_one(image)) for image in images]
            wins = tasks.create_task(
                win_rates(self.judge, images, games, self.swap_orders)
            )
        return [
            draw.result()
            | {
                "reward": (rate, *score.result()[1]),
                "reward_raw": (rate, *score.result()[0]),
            }
            for draw, rate, score in zip(draws, wins.result(), scores, strict=True)
        ]


if __name__ == "__main__":
    from typing import cast

    import torch
    from rich import print

    from flow_control.fc2.rewards import BaseJudge, BaseScorer, judge_registry
    from flow_control.fc2.rewards import scorer_registry as scorers
    from flow_control.fc2.rewards.normalize import AffineNormalize, Normalize
    from flow_control.fc2.samplers import Sampler

    @judge_registry.register("_quality")
    class _Judge(BaseJudge):
        """`0.5 + (q_a - q_b) / 2`, plus a position bias for the first row."""

        type: Literal["_quality"] = "_quality"

        async def judge(self, a: Row, b: Row) -> float:
            return 0.5 + (a["quality"] - b["quality"]) / 2 + 0.1

    @scorers.register("_signed")
    class _Scorer(BaseScorer):
        """`(q, -q)`, normalized `2x + 1`, the second component logged only."""

        type: Literal["_signed"] = "_signed"
        normalize: Normalize | None = AffineNormalize(scale=2, offset=1)

        @property
        def labels(self) -> tuple[str, ...]:
            return ("value", "negated")

        @property
        def weights(self) -> tuple[float, ...]:
            return (self.weight, 0.0)

        async def score(self, row: Row) -> tuple[float, ...]:
            return row["quality"], -row["quality"]

    class _Decode:
        async def decode_output(self, latents: torch.Tensor, row: Row) -> Row:
            return Row(quality=float(latents))

    quality = [0.2, 0.8, 0.5, 0.9]
    seed = 7
    drawn = {rollout_seed(seed, "candidate", i): q for i, q in enumerate(quality)}

    async def sample_one(
        row: Row, *, seed: int, sampler: Sampler, variant: str | None = None
    ) -> Row:
        return row | {"clean_latents": torch.tensor(drawn[seed])}

    def run(program: RoundRobinRolloutProgram) -> list[Row]:
        return asyncio.run(
            program.run(
                Row(prompt="p"),
                seed=seed,
                sample_one=sample_one,
                processor=cast(BaseProcessor, _Decode()),
                sampled=lambda: None,
            )
        )

    config = {
        "type": "round_robin",
        "candidates": 4,
        "judge": "_quality",
        "weight": 0.5,
        "reward": {"type": "_signed", "weight": 0.5},
    }
    program = RoundRobinRolloutProgram.model_validate(config)
    assert program.labels == ("round_robin", "_signed/value", "_signed/negated")
    assert program.weights == (0.5, 0.5, 0.0)
    # Every pair: 0.5 + (K q - sum q) / 2K with the judge's bias folded out,
    # ahead of the scorer's raw (q, -q) and normalized (2q + 1, 1 - 2q).
    rows = run(program)
    for row, q in zip(rows, quality, strict=True):
        rate = 0.5 + (4 * q - sum(quality)) / 8
        want = ((rate, q, -q), (rate, 2 * q + 1, 1 - 2 * q))
        got = (row["reward_raw"], row["reward"])
        assert torch.allclose(torch.tensor(got), torch.tensor(want)), (got, want)

    # Without scorers the win rate is the only component.
    bare = RoundRobinRolloutProgram.model_validate(config | {"reward": []})
    assert bare.labels == ("round_robin",) and bare.weights == (0.5,)
    assert [row["reward"] for row in run(bare)] == [row["reward"][:1] for row in rows]
    print("[green]round_robin: win rates ahead of normalized scorer columns[/green]")
