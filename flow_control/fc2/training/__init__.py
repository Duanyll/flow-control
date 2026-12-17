"""Supervised training with cached or on-demand row preparation."""

from collections.abc import Mapping
from typing import Literal

from flow_control.fc2.data import Data
from flow_control.fc2.runtime import Actor, Entry, entry_registry

from .sft import SFT
from .steps import Checkpoint, Steps, Update


@entry_registry.register("train")
class Train(Entry):
    type: Literal["train"] = "train"
    data: Data
    dynamics: SFT
    scheme: Steps

    def validate_actors(self, actors: Mapping[str, Actor]) -> None:
        if self.dynamics.dit.resolve(actors).learn is None:
            raise ValueError(
                f"SFT requires 'learn' on actor {self.dynamics.dit.name!r}"
            )

    async def main(self) -> float | None:
        async with self.data.open() as data:
            return await self.scheme.run(
                data, self.dynamics.update, self.dynamics.dit.get()
            )


__all__ = ["SFT", "Checkpoint", "Steps", "Train", "Update"]
