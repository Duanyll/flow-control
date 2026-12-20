"""Where each rollout endpoint is re-noised for training."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Annotated, Literal

import torch
from pydantic import Field, PositiveInt, SerializeAsAny

from flow_control.fc2.runtime import Config
from flow_control.utils.registry import Registry, RegistryUnion

from .timestep import LogitNormalTimestepWeighting, TimestepWeighting


class BaseTrainTimesteps(Config, ABC):
    @abstractmethod
    def draw(self, sigmas: Sequence[float], generator: torch.Generator) -> list[float]:
        """Training sigmas for one rollout whose samplers executed `sigmas`,
        terminal included. Every rollout of a batch with the same grid length
        gets the same number."""


train_timesteps_registry = Registry("fc2.train_timesteps", base=BaseTrainTimesteps)
TrainTimesteps = SerializeAsAny[
    Annotated[BaseTrainTimesteps, RegistryUnion(train_timesteps_registry, "type")]
]


@train_timesteps_registry.register("grid")
class GridTimesteps(BaseTrainTimesteps):
    """Step starts of the noisiest `window` fraction of the executed grid."""

    type: Literal["grid"] = "grid"
    count: PositiveInt | None = None
    """Timesteps per rollout. None takes `fraction` of the window."""
    fraction: float = Field(default=1.0, gt=0, le=1)
    """Fraction of the window to train on when `count` is None."""
    window: float = Field(default=1.0, gt=0, le=1)
    """Keep only the noisiest `window` fraction of the step starts."""
    exclude_first: bool = False
    """Skip the first step start, the pure-noise one."""
    mode: Literal["random", "stratified"] = "random"
    """`random` draws distinct starts; `stratified` one from each of `count`
    equal bins of the window."""

    def draw(self, sigmas: Sequence[float], generator: torch.Generator) -> list[float]:
        starts = sigmas[:-1]
        lo = 1 if self.exclude_first else 0
        hi = max(lo + 1, int(len(starts) * self.window))
        if hi > len(starts):
            raise RuntimeError(
                f"Rollout grid with {len(starts)} step(s) has no training "
                f"timestep in window [{lo}, {hi}); need at least {hi} steps."
            )
        n = hi - lo
        k = min(self.count, n) if self.count else max(1, int(n * self.fraction))
        if self.mode == "stratified":
            bounds = torch.linspace(lo, hi, k + 1)
            lower, upper = bounds[:-1].long(), bounds[1:].long()
            offsets = (torch.rand(k, generator=generator) * (upper - lower)).long()
            indices = (lower + offsets).clamp(lo, hi - 1).tolist()
        else:
            indices = (lo + torch.randperm(n, generator=generator)[:k]).tolist()
        return [starts[i] for i in indices]


@train_timesteps_registry.register("continuous")
class ContinuousTimesteps(BaseTrainTimesteps):
    """`count` draws from a timestep distribution, whatever grid was sampled."""

    type: Literal["continuous"] = "continuous"
    count: PositiveInt
    weighting: TimestepWeighting = LogitNormalTimestepWeighting()

    def draw(self, sigmas: Sequence[float], generator: torch.Generator) -> list[float]:
        return self.weighting.sample_timesteps(self.count, generator).tolist()


if __name__ == "__main__":
    from pydantic import TypeAdapter, ValidationError
    from rich import print

    generator = torch.Generator().manual_seed(0)
    uniform = tuple(1.0 - i / 10 for i in range(11))  # 10 steps and the terminal 0

    def indices(grid: GridTimesteps) -> list[int]:
        return [uniform.index(s) for s in grid.draw(uniform, generator)]

    # Without a count every start of the window [lo, hi) is drawn once.
    for mode in ("random", "stratified"):
        for window, exclude_first, lo, hi in ((1.0, True, 1, 10), (0.5, False, 0, 5)):
            grid = GridTimesteps(mode=mode, window=window, exclude_first=exclude_first)
            assert sorted(indices(grid)) == list(range(lo, hi)), (mode, window)
    # Stratified with fewer draws than starts: one start from each equal bin.
    stratified = GridTimesteps(mode="stratified", count=4)
    bins = ({0, 1}, {2, 3, 4}, {5, 6}, {7, 8, 9})
    seen = set()
    for _ in range(50):
        drawn = indices(stratified)
        assert all(i in b for i, b in zip(drawn, bins, strict=True)), drawn
        seen.update(drawn)
    assert seen == set(range(10)), seen
    assert len(GridTimesteps(fraction=0.25).draw(uniform, generator)) == 2
    # The window keeps at least one start: the first after the excluded one.
    assert indices(GridTimesteps(window=0.01, exclude_first=True)) == [1]
    for grid, sigmas in (
        (GridTimesteps(), (0.0,)),
        (GridTimesteps(exclude_first=True), (1.0, 0.0)),
    ):
        try:
            grid.draw(sigmas, generator)
        except RuntimeError as exc:
            print(f"short grid: {exc}")
        else:
            raise AssertionError(f"{grid!r} drew from {sigmas}")
    adapter = TypeAdapter(TrainTimesteps)
    for bad in ({"type": "grid", "fraction": 0.0}, {"type": "grid", "window": 1.5}):
        try:
            adapter.validate_python(bad)
        except ValidationError as exc:
            print(f"{bad}: {exc.errors()[0]['msg']}")
        else:
            raise AssertionError(f"{bad} validated")
    assert adapter.validate_python("grid") == GridTimesteps()
    print("[green]grid draws ok[/green]")
