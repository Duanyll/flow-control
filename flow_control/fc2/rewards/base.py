"""Scorers and judges are programs. Their models and clients are actors."""

from abc import ABC, abstractmethod
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, SerializeAsAny
from torch import Tensor

from flow_control.fc2.runtime import Actor, ActorName, Config, Row, host
from flow_control.utils.registry import Registry, RegistryUnion


class BaseScorer(Config, ABC):
    weight: float = 1.0

    @property
    def weights(self) -> tuple[float, ...]:
        """Multi-output scorers override this with a weight for each component."""
        return (self.weight,)

    @abstractmethod
    async def score(self, row: Row) -> float | tuple[float, ...]:
        """Score one candidate. The decoded image is available as clean_image."""


class BaseJudge(Config, ABC):
    async def prepare(self, row: Row) -> Row:
        """Share a temporary representation across all games of this member."""
        return row

    @abstractmethod
    async def judge(self, a: Row, b: Row) -> float:
        """Return the probability of preferring a over b, with 0.5 for a tie."""


class ImageReward(Actor, ABC):
    @abstractmethod
    async def score(self, image: Tensor) -> Tensor:
        """Return a scalar for a decoded BCHW image in [0, 1]."""


scorer_registry = Registry("fc2.scorer", base=BaseScorer)
judge_registry = Registry("fc2.judge", base=BaseJudge)


@scorer_registry.register("actor")
class ActorScorer(BaseScorer):
    type: Literal["actor"] = "actor"
    actor: ActorName[ImageReward]

    async def score(self, row: Row) -> float:
        value = await self.actor.get().score(row["clean_image"])
        return float(await host(value))


def _actor_shorthand(value: object) -> object:
    """A bare string names an image reward actor."""
    return {"type": "actor", "actor": value} if isinstance(value, str) else value


_Scorer = SerializeAsAny[Annotated[BaseScorer, RegistryUnion(scorer_registry, "type")]]
Scorer = Annotated[
    _Scorer,
    BeforeValidator(
        _actor_shorthand, json_schema_input_type=ActorName[ImageReward] | _Scorer
    ),
]
Judge = SerializeAsAny[Annotated[BaseJudge, RegistryUnion(judge_registry, "type")]]


def _scorers(value: object) -> object:
    return value if isinstance(value, (list, tuple)) else (value,)


_Components = Annotated[tuple[Scorer, ...], Field(min_length=1)]
Scorers = Annotated[
    _Components,
    BeforeValidator(_scorers, json_schema_input_type=Scorer | _Components),
]
