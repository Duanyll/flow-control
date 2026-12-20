"""Sample prompt batches ahead of the one that trains."""

from collections import deque
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Literal

from pydantic import BaseModel, NonNegativeInt

from flow_control.fc2.runtime import Binding, Row, Runtime, current, entry_registry

from .rollouts import BaseRollouts, Launch, Pending


def bound_actors(config: object) -> Iterator[str]:
    """The names of the actors a config binds, at any depth."""
    if isinstance(config, Binding):
        yield config.name
    elif isinstance(config, BaseModel):
        for name in type(config).model_fields:
            yield from bound_actors(getattr(config, name))
    elif isinstance(config, Mapping):
        for item in config.values():
            yield from bound_actors(item)
    elif isinstance(config, list | tuple):
        for item in config:
            yield from bound_actors(item)


def awake(rt: Runtime, placement: str, actor: str) -> set[int]:
    """The ranks on which `placement` keeps `actor` awake."""
    declared = rt.placements.get(placement)
    # Without a declaration it is `default`: every actor, wherever it can live.
    rule = "default" if declared is None else declared.root.get(actor)
    if rule is None:
        return set()
    if isinstance(rule, str):
        mesh = rt.world.topology.get(actor)
        return set(mesh.ranks if mesh else rt.world.ranks)
    return set(rule.ranks)


@entry_registry.register("lookahead")
class LookaheadRollouts(BaseRollouts):
    """Fixed placement. Work after sampled() may overlap the optimizer update."""

    type: Literal["lookahead"] = "lookahead"
    rollout_lookahead: NonNegativeInt = 1
    """Batches sampled ahead of training (N). Batch k + N is sampled before
    the entry waits for batch k's rewards, so N batches score while one trains
    and every batch trains under a policy N batches newer than the one that
    sampled it. 0 samples, scores and trains one batch at a time."""

    @property
    def default_in_flight(self) -> int:
        """`concurrency` programs that sample, and as many that score for each
        batch ahead. Without lookahead the scores are the batch's own."""
        return (max(self.rollout_lookahead, 1) + 1) * self.concurrency

    def check_validation_placement(self) -> None:
        """The batches ahead keep scoring while validation runs, so its
        placement must leave every actor they call awake where it is."""
        validation = self.validation
        if (
            validation is None
            or validation.placement is None
            or not self.rollout_lookahead
        ):
            return
        rt = current()
        fixed, during = rt.initial, validation.placement
        # The scorers, judges and LLM clients of the program, and the VAE that
        # decodes a candidate for them.
        called = {*bound_actors(self.rollout), self.processor.preset.vae.name}
        asleep = {
            name: sorted(awake(rt, fixed, name) - awake(rt, during, name))
            for name in sorted(called)
        }
        if any(asleep.values()):
            where = ", ".join(
                f"{name!r} on ranks {ranks}" for name, ranks in asleep.items() if ranks
            )
            raise ValueError(
                f"validation.placement {during!r} puts actors to sleep that the "
                "prompt batches sampled ahead still call while validation runs: "
                f"{where}. Keep them awake there in {during!r}, leave "
                "validation.placement unset, or set rollout_lookahead to 0."
            )

    async def batches(self, start: int, launch: Launch) -> AsyncIterator[list[Row]]:
        self.check_validation_placement()
        entries = current().world.entries
        pending: deque[Pending] = deque()
        for step in range(start, self.steps):
            # Every entry has finished the updates of the batches before
            # `step`, so what is launched now is sampled by version `step`.
            await entries.barrier()
            # Keep `rollout_lookahead` batches beyond this one in flight. The
            # first step of a run, resumed or not, launches all of them.
            while (
                len(pending) <= self.rollout_lookahead
                and (ahead := step + len(pending)) < self.steps
            ):
                pending.append(await launch(ahead, step))
            # A launch returns once every local program has released the
            # policy, and the reward gather of the update waits for every
            # entry: no update starts under a batch that still reads it.
            yield await self.finish(pending.popleft())


if __name__ == "__main__":
    import asyncio
    from types import SimpleNamespace

    from rich import print

    from flow_control.fc2.processors.vaes.base import VAE
    from flow_control.fc2.processors.vaes.identity import IdentityVAE
    from flow_control.fc2.rewards.scorers.brightness import BrightnessReward
    from flow_control.fc2.rollouts.programs.pointwise import PointwiseRolloutProgram
    from flow_control.fc2.runtime import Entry

    STEPS = 5

    def entry(depth: int, placement: str | None = None) -> LookaheadRollouts:
        """Only the fields `batches` reads."""
        return LookaheadRollouts.model_construct(
            steps=STEPS,
            concurrency=4,
            rollout_lookahead=depth,
            rollout=PointwiseRolloutProgram.model_validate({"reward": "reward"}),
            processor=SimpleNamespace(preset=SimpleNamespace(vae=Binding("vae", VAE))),
            validation=placement and SimpleNamespace(placement=placement),
        )

    def schedule(depth: int, start: int) -> list[tuple[int, ...]]:
        """FC1 `_prime_rollouts` then `_run_epoch`: (batch, version) per launch,
        (batch,) per training step."""
        events: list[tuple[int, ...]] = [
            (batch, start) for batch in range(start, min(start + depth, STEPS))
        ]
        for step in range(start, STEPS):
            if step + depth < STEPS:
                events.append((step + depth, step))
            events.append((step,))
        return events

    async def trace(depth: int, start: int) -> list[tuple[int, ...]]:
        """What `batches` launches and yields, with a launch that scores at once."""
        events: list[tuple[int, ...]] = []

        async def launch(step: int, version: int) -> Pending:
            async def rows() -> list[Row]:
                return [Row(batch=step, policy_version=version)]

            events.append((step, version))
            return Pending([asyncio.create_task(rows())])

        step = start
        async for (row,) in entry(depth).batches(start, launch):
            # Batch `step` trains next, sampled `depth` batches ago.
            version = max(start, step - depth)
            assert row == Row(batch=step, policy_version=version), row
            events.append((step,))
            step += 1
        return events

    class _Check(Entry):
        type: Literal["lookahead-check"] = "lookahead-check"

        async def main(self) -> None:
            for depth in range(4):
                assert entry(depth).default_in_flight == 4 * max(depth + 1, 2)
                for start in (0, 2):
                    events = await trace(depth, start)
                    assert events == schedule(depth, start), (depth, start, events)

            # `draw` puts the scorer to sleep under the batches in flight.
            for depth, placement in ((2, None), (2, "keep"), (0, "draw")):
                entry(depth, placement).check_validation_placement()
            try:
                entry(2, "draw").check_validation_placement()
            except ValueError as error:
                assert "'reward' on ranks [0]" in str(error), error
            else:
                raise AssertionError("a placement without the scorer passed")

    Runtime(
        device="cpu",
        actors={"reward": BrightnessReward(), "vae": IdentityVAE()},
        initial="fit",
        placements={
            "fit": {"reward": "default", "vae": "default"},
            "keep": {"reward": "default", "vae": "default"},
            "draw": {"vae": "default"},
        },
        entry=_Check(),
    ).run()
    print("[green]launch order, sampling versions and the validation rule ok[/green]")
