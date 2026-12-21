"""One request becomes one decoded row. Batch inference, validation and serving share it."""

import hashlib
from collections.abc import Sequence

import torch
from torch import Tensor

from flow_control.fc2.models import Sampling
from flow_control.fc2.processors import Processor
from flow_control.fc2.rewards import BaseScorer, Scorers, score_all
from flow_control.fc2.runtime import Config, Row, span


class Generation(Config):
    """How a prepared row is sampled, decoded and scored.

    A request with other settings is a copy of this config with those fields
    replaced. The actors it names stay as the job declared them.
    """

    processor: Processor
    sampling: Sampling
    seed: int = 0
    reward: Scorers | None = None
    """Scorers applied to every sample."""

    def seeds(self, key: str) -> tuple[int, int, int]:
        """The initial noise, the sampler's own randomness and the draw of
        stored posteriors for a sample key.

        Variants and training steps are compared at exactly the same noise and
        conditions.
        """
        digest = hashlib.sha256(f"{self.seed}:{key}".encode()).digest()
        noise, sampling, posterior = (
            int.from_bytes(digest[start : start + 8], "little") for start in (0, 8, 16)
        )
        return noise, sampling, posterior

    def resample(self, row: Row) -> Row:
        """`row` with every stored `[2, ...]` posterior drawn once, from a
        generator on the row's device keyed by the seed and the row's key."""
        for name in self.processor.posterior_fields:
            value = row.get(name)
            first = value[0] if isinstance(value, tuple) and value else value
            if isinstance(first, Tensor):
                generator = torch.Generator(first.device)
                generator.manual_seed(self.seeds(row["key"])[2])
                return self.processor.resample(row, generator)
        return row

    async def draw(self, row: Row, *, variant: str | None = None) -> tuple[Row, Row]:
        """Sample a prepared row once under `variant`, or the configured one.

        Returns the sample, the row with its posteriors drawn, `clean_latents`
        at the endpoint, the executed `sigmas` and everything the task decoded,
        and apart the fields `decode_output` produced, `clean_image` included.
        """
        sampling = (
            self.sampling
            if variant is None
            else self.sampling.model_copy(update={"variant": variant})
        )
        row = self.resample(row)
        seed, sampling_seed, _ = self.seeds(row["key"])
        request = self.processor.initialize_latents(row, seed) | {
            "sampling_seed": sampling_seed
        }
        with span("sample"):
            result = await sampling(request)
        with span("decode"):
            decoded = await self.processor.decode_output(result["latents"], row)
        endpoint = {"clean_latents": result["latents"], "sigmas": result["sigmas"]}
        return row | endpoint | decoded, decoded

    async def __call__(self, row: Row, *, variant: str | None = None) -> Row:
        """The sample of `draw` alone."""
        sample, _ = await self.draw(row, variant=variant)
        return sample

    async def score(
        self, sample: Row, scorers: Sequence[BaseScorer] | None = None
    ) -> Row:
        """Add `reward`, the normalized components, and `reward_raw`, as a
        rollout row carries them. `scorers` replaces the configured ones."""
        scorers = (self.reward or ()) if scorers is None else scorers
        if not scorers:
            return sample
        raw, normalized = await score_all(scorers, sample)
        return sample | {"reward": normalized, "reward_raw": raw}


if __name__ == "__main__":
    from rich import print

    from flow_control.fc2 import register_builtins

    register_builtins()
    generation = Generation.model_validate(
        {
            "processor": {"task": "tie", "preset": "flux1"},
            "sampling": {"dit": "policy"},
            "seed": 3,
        }
    )
    stored = torch.stack([torch.randn(4, 8), torch.rand(4, 8)])
    reference = torch.stack([torch.randn(2, 8), torch.rand(2, 8)])
    row = Row(
        key="a",
        clean_latents=stored,
        reference_latents=(reference, torch.ones(1, 3, 8)),
        other=stored,
    )

    # One generator keyed by (seed, key) draws the processor's fields in order,
    # mean + std * eps, as FC1's `processor.resample` with that generator.
    drawn = generation.resample(row)
    generator = torch.Generator().manual_seed(generation.seeds("a")[2])
    for name, posterior in (
        ("clean_latents", stored),
        ("reference_latents", reference),
    ):
        eps = torch.randn(1, *posterior.shape[1:], generator=generator)
        value = drawn[name] if name == "clean_latents" else drawn[name][0]
        assert torch.equal(value, posterior[:1] + posterior[1:] * eps), name
    assert drawn["reference_latents"][1] is row["reference_latents"][1]
    assert drawn["other"] is stored
    again = generation.resample(row)
    assert torch.equal(again["clean_latents"], drawn["clean_latents"])
    other_seed = generation.model_copy(update={"seed": 4}).resample(row)
    other_key = generation.resample(row | {"key": "b"})
    for changed in (other_seed, other_key):
        assert not torch.equal(changed["clean_latents"], drawn["clean_latents"])
    # A row without a stored posterior is returned as it is.
    assert generation.resample(Row(key="a", prompt="p")) == Row(key="a", prompt="p")
    noise, sampling, posterior = generation.seeds("a")
    assert len({noise, sampling, posterior}) == 3
    print("[green]stored posteriors are drawn per (seed, key) as FC1 resample[/green]")
