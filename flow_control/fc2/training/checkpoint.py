"""Checkpoint a completed optimizer update. Only the actor sees live model state.

A snapshot pairs the model's training state with the entry's progress: the plan
it must match on resume, the committed step and `state`, named JSON values the
entry carries between updates on behalf of its algorithm. When to save and
what to resume is decided here; `flow_control.fc2.checkpoints` stores it.
"""

import asyncio
import time
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

from pydantic import NonNegativeFloat, NonNegativeInt

from flow_control.fc2.checkpoints import dcp, single
from flow_control.fc2.checkpoints.manifest import Tier, check_plan
from flow_control.fc2.models import LearnableMixin
from flow_control.fc2.observability.run import current_run
from flow_control.fc2.runtime import Config, current
from flow_control.utils.logging import get_logger

logger = get_logger(__name__)

AUTO = "$auto"


class Checkpoint(Config):
    """A .pt file on one rank, or a directory of DCP snapshots on any number
    of ranks.

    A directory keeps three tiers. Rolling snapshots bound the work a killed
    job loses, archival ones are the reference points of a run, and the final
    one marks a run that reached its target step. A .pt file is one snapshot,
    replaced on the rolling clock and at the target step.
    """

    path: Path
    """A `.pt` file, a directory, or `$auto` for `checkpoints` in the directory
    of the entry's run."""
    seconds: NonNegativeFloat = 1800
    """Rolling: save a step once the last rolling save is this old, into the
    slot `latest.json` does not name. 0 disables rolling saves."""
    checkpoint_interval: NonNegativeInt = 0
    """Archival: save `step_<7 digits>` every this many steps and at the target
    step. 0 disables archival saves. Then the target step goes to the rolling
    slot, so that a longer run can resume it."""
    max_checkpoints: int = 5
    """Archival snapshots to keep. 0 or less keeps all."""
    resume: bool | Path = False
    """True resumes the rolling or archival snapshot that was committed last
    and starts at step 0 when there is none. A path resumes that snapshot
    directory or `.pt` file. `step_<7 digits>_final` of the target step is
    resumed only by its path."""

    def root(self) -> Path:
        if str(self.path) != AUTO:
            return self.path
        run = current_run()
        if run is None:
            raise ValueError(
                f"Checkpoint path {AUTO!r} is the entry's run directory: declare 'run'"
            )
        return run.directory / "checkpoints"

    def check_path(self) -> None:
        files = [p for p in (self.path, self.resume) if isinstance(p, Path)]
        if any(p.suffix == ".pt" for p in files) and current().world.entries.size > 1:
            raise ValueError(
                "Sharded training requires a checkpoint directory instead of a .pt file"
            )
        if self.path.suffix == ".pt" and self.checkpoint_interval > 0:
            raise ValueError(
                "checkpoint_interval requires a checkpoint directory. "
                "A .pt file holds one snapshot"
            )
        self.root()

    async def due(self, step: int, target: int, elapsed: float) -> list[Tier]:
        """The tiers that save `step`, on the leader's clock. Every entry calls."""
        last = step == target
        single_file = self.path.suffix == ".pt"
        archival = self.checkpoint_interval > 0 and (
            last or step % self.checkpoint_interval == 0
        )
        rolling = last and not archival and (single_file or self.seconds > 0)
        if not rolling and self.seconds > 0:
            rolling = await current().world.entries.broadcast(elapsed >= self.seconds)
        tiers: list[Tier] = []
        if archival:
            tiers.append("archival")
        if rolling:
            tiers.append("rolling")
        if last and not single_file:
            tiers.append("final")
        return tiers

    async def save(
        self,
        model: LearnableMixin,
        plan: dict[str, int],
        step: int,
        state: Mapping[str, Any],
        tier: Tier,
    ) -> asyncio.Future[Any] | None:
        progress = {**plan, "step": step, "state": dict(state)}
        if self.path.suffix == ".pt":
            snapshot = {**progress, "model": await model.training_state()}
            await asyncio.to_thread(single.write, self.path, snapshot)
            logger.info("Saved step %d to %s", step, self.path)
            return None
        return asyncio.wrap_future(
            await dcp.start_save(
                model, self.root(), tier, progress, self.max_checkpoints
            )
        )

    async def restore(
        self, model: LearnableMixin, plan: dict[str, int]
    ) -> tuple[int, dict[str, Any]]:
        """The committed step and the named state saved with it. Step 0 and no
        state when `resume` is true and nothing was committed yet."""
        resume = self.resume
        named = isinstance(resume, Path)
        source = resume if isinstance(resume, Path) else self.root()
        progress = None
        if source.suffix != ".pt":
            progress = await dcp.load(model, source, plan, latest=not named)
        elif named or await asyncio.to_thread(source.exists):
            progress = await asyncio.to_thread(single.read, source)
            check_plan(source, progress, plan)
            await model.restore(progress["model"])
        if progress is None:
            logger.info("No committed snapshot in %s. Starting at step 0", source)
            return 0, {}
        return progress["step"], progress.get("state", {})


_NO_STATE: Mapping[str, Any] = MappingProxyType({})


class Save(Protocol):
    async def __call__(self, step: int, state: Mapping[str, Any] = ...) -> None:
        """Save `step` if it is due. `state` is the entry's named state as of
        that step: JSON values, equal on every entry."""


@asynccontextmanager
async def saves(
    checkpoint: Checkpoint | None,
    model: LearnableMixin,
    plan: dict[str, int],
    target: int,
) -> AsyncGenerator[Save]:
    """Save completed updates on the leader's clock. Keep one upload in flight:
    a step that several tiers save waits for all but its last upload."""
    last = time.monotonic()
    pending = None

    async def save(step: int, state: Mapping[str, Any] = _NO_STATE) -> None:
        nonlocal pending, last
        if checkpoint is None:
            return
        for tier in await checkpoint.due(step, target, time.monotonic() - last):
            if pending is not None:
                await asyncio.shield(pending)
            pending = await checkpoint.save(model, plan, step, state, tier)
            if tier == "rolling":
                last = time.monotonic()

    try:
        yield save
    finally:
        if pending is not None:
            await pending


if __name__ == "__main__":
    from typing import Literal

    from rich import print

    from flow_control.fc2.runtime import Entry, Runtime

    class _Check(Entry):
        type: Literal["checkpoint-check"] = "checkpoint-check"

        async def main(self) -> None:
            root = Path("root")
            tiers = Checkpoint(path=root, checkpoint_interval=2, seconds=60)
            assert await tiers.due(1, 4, elapsed=10) == []
            assert await tiers.due(1, 4, elapsed=90) == ["rolling"]
            assert await tiers.due(2, 4, elapsed=90) == ["archival", "rolling"]
            # The target step forces the archival save, not the rolling one.
            assert await tiers.due(3, 3, elapsed=10) == ["archival", "final"]
            # Without archival saves the slot keeps the target step resumable.
            assert await Checkpoint(path=root).due(4, 4, 0) == ["rolling", "final"]
            assert await Checkpoint(path=root, seconds=0).due(4, 4, 0) == ["final"]
            file = Checkpoint(path=Path("one.pt"), seconds=0)
            assert await file.due(3, 4, 1e9) == []
            assert await file.due(4, 4, 0) == ["rolling"]
            for wrong in (
                Checkpoint(path=Path("one.pt"), checkpoint_interval=1),
                Checkpoint(path=Path(AUTO)),  # no run declared
            ):
                try:
                    wrong.check_path()
                except ValueError:
                    continue
                raise AssertionError(f"{wrong} passed check_path")

    Runtime(device="cpu", entry=_Check()).run()
    print("[green]tiers due per step and path checks ok[/green]")
