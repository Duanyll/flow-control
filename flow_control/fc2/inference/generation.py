"""One request becomes one decoded row. Batch inference, validation and serving share it."""

import hashlib
from collections.abc import Sequence

from flow_control.fc2.models import Sampling
from flow_control.fc2.processors import Processor
from flow_control.fc2.rewards import BaseScorer, Scorers, score_all
from flow_control.fc2.runtime import Config, Row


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

    def seeds(self, key: str) -> tuple[int, int]:
        """The initial noise and the sampler's own randomness for a sample key.

        Variants and training steps are compared at exactly the same noise.
        """
        digest = hashlib.sha256(f"{self.seed}:{key}".encode()).digest()
        return (
            int.from_bytes(digest[:8], "little"),
            int.from_bytes(digest[8:16], "little"),
        )

    async def __call__(self, row: Row, *, variant: str | None = None) -> Row:
        """Sample a prepared row once under `variant`, or the configured one.

        Returns the row with `clean_latents` at the endpoint, the executed
        `sigmas` and everything the task decodes, `clean_image` included.
        """
        sampling = (
            self.sampling
            if variant is None
            else self.sampling.model_copy(update={"variant": variant})
        )
        seed, sampling_seed = self.seeds(row["key"])
        request = self.processor.initialize_latents(row, seed) | {
            "sampling_seed": sampling_seed
        }
        result = await sampling(request)
        sample = row | {"clean_latents": result["latents"], "sigmas": result["sigmas"]}
        return sample | await self.processor.decode_output(result["latents"], row)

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
