"""Scorers and judges are programs. Their models and clients are actors."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Sequence
from contextvars import ContextVar
from typing import Annotated, Literal, Protocol

import torch
from pydantic import AfterValidator, BeforeValidator, PositiveInt, SerializeAsAny
from torch import Tensor

from flow_control.fc2.runtime import Actor, ActorName, Config, Row, host, op, rpc
from flow_control.utils.registry import Registry, RegistryUnion

from .normalize import IdentityNormalize, Normalize


class RequestRecorder(Protocol):
    """Stamps reward requests: `on_submit` as one is issued, `on_done` with
    its index once it returned or raised."""

    def on_submit(self) -> int: ...

    def on_done(self, index: int) -> None: ...


reward_requests: ContextVar[RequestRecorder | None] = ContextVar(
    "reward_requests", default=None
)
"""The recorder of the current prompt program, set by the entry around it.
`score_all` records each scorer call and `preference` each judge order."""


async def recorded[T](request: Awaitable[T]) -> T:
    """Await one reward request, stamped by the current recorder if there is one."""
    recorder = reward_requests.get()
    if recorder is None:
        return await request
    index = recorder.on_submit()
    try:
        return await request
    finally:
        recorder.on_done(index)


class BaseScorer(Config, ABC):
    """Score one candidate on one or more components.

    `score` returns raw, model-native values. Whoever calls it applies
    `normalized`, so logs can show both.
    """

    name: str | None = None
    """Prefix of this scorer's labels. Defaults to its type tag."""
    weight: float = 1.0
    normalize: Normalize | None = None
    """Element-wise transform of the raw scores. None takes the scorer's default."""

    @property
    def label(self) -> str:
        return self.name or getattr(self, "type", type(self).__name__)

    @property
    def labels(self) -> tuple[str, ...]:
        """One name per component. A multi-output scorer overrides this."""
        return ("score",)

    @property
    def weights(self) -> tuple[float, ...]:
        """One weight per component, `weight` included. Zero logs a component
        without training on it."""
        return (self.weight,) * len(self.labels)

    def normalized(self, raw: Tensor) -> Tensor:
        return (self.normalize or IdentityNormalize()).apply(raw)

    @abstractmethod
    async def score(self, row: Row) -> float | tuple[float, ...]:
        """Raw scores of one candidate, one per label. The row holds the
        prompt's fields and what the task decoded, `clean_image` among them."""


class BaseJudge(Config, ABC):
    async def prepare(self, row: Row) -> Row:
        """Share a temporary representation across all games of this member."""
        return row

    @abstractmethod
    async def judge(self, a: Row, b: Row) -> float:
        """Return the probability of preferring a over b, with 0.5 for a tie."""


class RewardModel(Actor, ABC):
    """A model, tokenizer or session that scores rows, shared by name.

    An implementation loads in `load` and scores in `score_batch`. Requests
    from every program and rank that binds the actor share its batches.
    """

    micro_batch_size: PositiveInt = 32
    normalize: Normalize = IdentityNormalize()
    """What a scorer bound to this actor applies unless it names its own."""

    @property
    def fields(self) -> frozenset[str]:
        """Row keys the model reads. Only these travel to the rank that hosts it."""
        return frozenset({"clean_image"})

    @property
    def labels(self) -> tuple[str, ...]:
        return ("score",)

    @property
    def weights(self) -> tuple[float, ...]:
        """Relative weight of each component before a scorer's own `weight`."""
        return (1.0,) * len(self.labels)

    def project(self, row: Row) -> tuple[Row]:
        return (row.pick(*self.fields),)

    @rpc(inputs="project")
    async def score(self, row: Row) -> Tensor:
        """Raw scores of one row as `[C]`, one per label."""
        return await self._score("score", row)

    @op.batch(limit="micro_batch_size")
    @torch.no_grad()
    def _score(self, mode: str, rows: list[Row]) -> list[Tensor]:
        return self.score_batch(rows)

    @abstractmethod
    def score_batch(self, rows: list[Row]) -> list[Tensor]:
        """Device thread, no grad. One `[C]` tensor per row. Tensors of a row
        are on this actor's device, images as `[1, C, H, W]` in `[0, 1]`."""


scorer_registry = Registry("fc2.scorer", base=BaseScorer)
judge_registry = Registry("fc2.judge", base=BaseJudge)


@scorer_registry.register("actor")
class ActorScorer(BaseScorer):
    """The scoring program of any `RewardModel`. It takes labels, component
    weights and the default normalization from the actor it binds."""

    type: Literal["actor"] = "actor"
    actor: ActorName[RewardModel]

    @property
    def label(self) -> str:
        return self.name or self.actor.name

    @property
    def labels(self) -> tuple[str, ...]:
        return self.actor.get().labels

    @property
    def weights(self) -> tuple[float, ...]:
        return tuple(self.weight * w for w in self.actor.get().weights)

    def normalized(self, raw: Tensor) -> Tensor:
        return (self.normalize or self.actor.get().normalize).apply(raw)

    async def score(self, row: Row) -> tuple[float, ...]:
        value = await self.actor.get().score(row)
        return tuple((await host(value)).float().tolist())


def _actor_shorthand(value: object) -> object:
    """A bare string names a reward model actor."""
    return {"type": "actor", "actor": value} if isinstance(value, str) else value


_Scorer = SerializeAsAny[Annotated[BaseScorer, RegistryUnion(scorer_registry, "type")]]
Scorer = Annotated[
    _Scorer,
    BeforeValidator(
        _actor_shorthand, json_schema_input_type=ActorName[RewardModel] | _Scorer
    ),
]
Judge = SerializeAsAny[Annotated[BaseJudge, RegistryUnion(judge_registry, "type")]]


def _scorers(value: object) -> object:
    return value if isinstance(value, (list, tuple)) else (value,)


def _unique_labels(scorers: tuple[BaseScorer, ...]) -> tuple[BaseScorer, ...]:
    labels = [scorer.label for scorer in scorers]
    for label in labels:
        if labels.count(label) > 1:
            raise ValueError(
                f"Two scorers are labelled {label!r}; give one a distinct `name`."
            )
    return scorers


_Components = tuple[Scorer, ...]
Scorers = Annotated[
    _Components,
    BeforeValidator(_scorers, json_schema_input_type=Scorer | _Components),
    AfterValidator(_unique_labels),
]
"""One scorer or a list of them, possibly empty. Components concatenate in
list order and labels are unique."""


def component_labels(scorers: Sequence[BaseScorer]) -> tuple[str, ...]:
    """`<label>` for a scorer with one component, `<label>/<component>` otherwise."""
    return tuple(
        scorer.label if len(scorer.labels) == 1 else f"{scorer.label}/{component}"
        for scorer in scorers
        for component in scorer.labels
    )


def component_weights(scorers: Sequence[BaseScorer]) -> tuple[float, ...]:
    return tuple(weight for scorer in scorers for weight in scorer.weights)


async def score_all(
    scorers: Sequence[BaseScorer], row: Row
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Raw and normalized components of every scorer for one candidate, in
    declaration order. The scorers run concurrently, each call one request."""
    async with asyncio.TaskGroup() as tasks:
        jobs = [tasks.create_task(recorded(scorer.score(row))) for scorer in scorers]
    raw: list[float] = []
    normalized: list[float] = []
    for scorer, job in zip(scorers, jobs, strict=True):
        value = job.result()
        values = value if isinstance(value, tuple) else (value,)
        if len(values) != len(scorer.weights):
            raise ValueError(
                f"Scorer {scorer.label!r} returned {len(values)} scores for {len(scorer.weights)} components"
            )
        raw.extend(values)
        normalized.extend(scorer.normalized(torch.tensor(values)).tolist())
    return tuple(raw), tuple(normalized)


if __name__ == "__main__":
    from pydantic import TypeAdapter
    from rich import print

    # Run as a script, this file is a second copy of the module the package
    # imported. Register on the package's classes.
    from flow_control.fc2.rewards import base as package
    from flow_control.fc2.rewards.normalize import AffineNormalize
    from flow_control.fc2.runtime import Entry, Runtime, actor_registry

    batches: list[int] = []

    @actor_registry.register("_pair")
    class _Pair(package.RewardModel):
        """Two components of a row's `value`, halved by default."""

        type: Literal["_pair"] = "_pair"
        normalize: Normalize = AffineNormalize(scale=0.5)

        @property
        def fields(self) -> frozenset[str]:
            return frozenset({"value"})

        @property
        def labels(self) -> tuple[str, ...]:
            return ("value", "negated")

        @property
        def weights(self) -> tuple[float, ...]:
            return (1.0, 0.0)

        def score_batch(self, rows: list[Row]) -> list[Tensor]:
            assert all(set(row) == {"value"} for row in rows), rows
            batches.append(len(rows))
            return [torch.stack([row["value"], -row["value"]]) for row in rows]

    @package.scorer_registry.register("_double")
    class _Double(package.BaseScorer):
        type: Literal["_double"] = "_double"

        async def score(self, row: Row) -> float:
            await asyncio.sleep(0.01 * float(3 - row["value"]))  # out of order
            return 2 * float(row["value"])

    class _Recorder:
        def __init__(self) -> None:
            self.done: list[int | None] = []

        def on_submit(self) -> int:
            self.done.append(None)
            return len(self.done) - 1

        def on_done(self, index: int) -> None:
            self.done[index] = index

    class _Check(Entry):
        async def main(self) -> None:
            components = TypeAdapter(package.Scorers)
            # Labels must be unique: an actor scorer is labelled by its actor.
            try:
                components.validate_python(["pair", {"type": "actor", "actor": "pair"}])
            except ValueError as error:
                assert "labelled 'pair'" in str(error), error
            else:
                raise AssertionError("two scorers labelled 'pair' must be rejected")
            assert components.validate_python([]) == ()
            scorers = components.validate_python(
                [
                    {"type": "actor", "actor": "pair", "weight": 0.5},
                    {"type": "actor", "actor": "pair", "name": "own"},
                    "_double",
                ]
            )
            assert [type(s).__name__ for s in scorers[:2]] == ["ActorScorer"] * 2
            scorers = (
                scorers[0],
                scorers[1].model_copy(
                    update={"name": "own", "normalize": AffineNormalize(offset=1)}
                ),
                _Double(weight=2),
            )
            assert package.component_labels(scorers) == (
                "pair/value",
                "pair/negated",
                "own/value",
                "own/negated",
                "_double",
            )
            assert package.component_weights(scorers) == (0.5, 0.0, 1.0, 0.0, 2.0)
            rows = [
                Row(value=torch.tensor(float(v)), other="kept here") for v in (1, 2)
            ]
            recorder = _Recorder()

            async def recording(
                row: Row,
            ) -> tuple[tuple[float, ...], tuple[float, ...]]:
                package.reward_requests.set(recorder)
                return await package.score_all(scorers, row)

            results = await asyncio.gather(
                recording(rows[0]), package.score_all(scorers, rows[1])
            )
            assert results[0] == ((1, -1, 1, -1, 2), (0.5, -0.5, 2, 0, 2)), results
            assert results[1][0] == (2, -2, 2, -2, 4)
            # Both rows and both scorers that bind the actor shared one batch.
            assert batches == [4], batches
            # One request per scorer call, only where the recorder was set.
            assert recorder.done == [0, 1, 2], recorder.done
            assert package.reward_requests.get() is None

    Runtime(actors={"pair": _Pair()}, entry=_Check(), device="cpu").run()
    print(
        "[green]scorers: unique labels, weights, normalization, shared batches"
        " and recorded requests[/green]"
    )
