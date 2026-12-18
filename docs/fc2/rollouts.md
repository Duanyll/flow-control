# Rollout training

The [NFT](../../examples/fc2/nft.jsonc) and [GRPO](../../examples/fc2/grpo.jsonc) jobs use the same pointwise brightness reward. Run them from the repository root with access to FLUX.1-dev.

```sh
uv run flow-control fc2 examples/fc2/nft.jsonc
uv run flow-control fc2 examples/fc2/grpo.jsonc
```

## Who owns a prompt?

One update reads `entry.prompts` consecutive rows, wrapping at the end of the source. Each prompt occurrence belongs to one entry rank, round-robin. That rank prepares its conditions once and calls the [program](../../flow_control/fc2/rollouts/base.py). `entry.concurrency` limits concurrent prompt groups per phase. The program controls fan-out within a group. Model calls still follow actor placement.

- `sample(prompt, *, seed, sample_one)` can return any local Python value. Supply a distinct seed to `sample_one(row, *, seed, sampler, variant=None)` for each candidate. It initializes noise and calls the dynamics. A program can change the input row, sampler or variant for each call.
- `finish(group, *, processor)` returns the rows to rank and train. Each carries a scalar or tuple `reward`. Keep auxiliary samples in the group until their last use. Images decoded for comparison can be discarded before training.
- `advantages(batch)` runs on the gathered numeric columns. Each entry computes the same global result and attaches its own slice. The runtime never sees the program's group type.

`NftDynamics` samples the `old` variant by default and can delegate the entire sampler. It re-noises endpoints and reads the teacher at update time. `GrpoDynamics` samples locally and records the actual Euler SDE transition, stochastic points and log probabilities for replay. The program can select different SDE settings on different calls.

## Built-in programs

`pointwise` scores each decoded candidate independently. `reward` accepts an image reward actor name, one scorer, or a list of scorers. A component's weight controls its contribution to the estimate. See [LLM clients and rewards](llm.md) for vision setup.

To compare candidates, replace `entry.rollout` in the NFT example with the following object. Add a vision client actor named `judge` to the sample placement. The model must accept two images.

```json
{
  "type": "round_robin",
  "candidates": 6,
  "sampler": {"type": "grid", "steps": 8, "shift": "linear"},
  "judge": {"type": "vision", "llm": "judge"},
  "opponents": 2,
  "swap_orders": true,
  "weight": 0.9,
  "reward": [{"type": "actor", "actor": "reward", "weight": 0.1}]
}
```

Each candidate meets its two neighbors on a seeded random cycle. Omit `opponents` for all pairs. With both orders enabled, the score for A is `(p(A,B) + 1 - p(B,A)) / 2`. The mean win rate precedes the optional pointwise columns. `VisionJudge.prepare` encodes each image once per group.

## Custom programs

Register a frozen `BaseRolloutProgram[G]` with `rollout_registry` and load the module through `imports`. For example, a program can sample a base anchor once per prompt and train only on the policy candidate. Global normalization lets a prompt with a single candidate contribute a signal.

```python
import asyncio
from typing import Literal

from flow_control.fc2.processors import BaseProcessor
from flow_control.fc2.rewards import Judge
from flow_control.fc2.rollouts import (
    BaseRolloutProgram, GlobalAdvantage, SampleOne, rollout_registry, rollout_seed,
)
from flow_control.fc2.rollouts.pairwise import preference
from flow_control.fc2.rollouts.programs.candidates import decoded
from flow_control.fc2.runtime import Row


@rollout_registry.register("anchored")
class AnchoredRolloutProgram(BaseRolloutProgram[tuple[Row, Row]]):
    type: Literal["anchored"] = "anchored"
    judge: Judge
    advantage: GlobalAdvantage = GlobalAdvantage()

    async def sample(self, prompt: Row, *, seed: int, sample_one: SampleOne):
        async with asyncio.TaskGroup() as tasks:
            candidate = tasks.create_task(sample_one(prompt, seed=seed, sampler=self.sampler))
            anchor = tasks.create_task(sample_one(
                prompt, seed=rollout_seed(seed, "anchor"), sampler=self.sampler, variant="base"
            ))
        return candidate.result(), anchor.result()

    async def finish(self, group: tuple[Row, Row], *, processor: BaseProcessor):
        candidate, anchor = group
        a, b = await asyncio.gather(decoded(candidate, processor), decoded(anchor, processor))
        return [candidate | {"reward": await preference(self.judge, a, b)}]
```

## Advantage and update

The entry gathers counts and a padded numeric table on the entry Gloo group. It removes padding before any statistics. A prompt group can return zero or more rows. At least one training row must be returned across the batch. Images, latent tensors and GRPO trajectories stay local during this exchange.

| `rollout.advantage.type` | Calculation |
|---|---|
| `per_prompt` (default) | Combine columns by weight, subtract each prompt's mean and divide by the standard deviation of the combined rewards across the whole batch. Set `use_global_std` to false for each prompt's own standard deviation. |
| `global` | Standardize the weighted sum over the batch. |
| `gdpo` | Standardize each column within each prompt, combine by weight and standardize over the batch. The two examples explicitly select this to retain the original FC2 convention. |

Each standard deviation uses population variance and adds `eps` (default 0.0001). A custom estimator can declare `fields` or a program can override `advantage_fields` to include scalar flags. Its `Advantages` holds one value per returned row and optional loss weights in [0, 1].

The objective is `sum(loss_weight * loss) / number_of_returned_rows`. An advantage of zero can still produce a reconstruction or KL gradient. Zero-weight rows remain in the statistics and denominator and skip the training forward. Omit an opponent from `finish` to exclude it from both. An all-zero-weight batch still takes an optimizer step, which can apply momentum or weight decay.

`micro_batch` limits rows sharing one backward per entry. A replica with no work in a round participates through one minimal zero-gradient forward. Use the default deferred gradient reduction for variable forward counts.

## Scheduling and recovery

`bulk` completes sampling and finishing inside `entry.placement`, switches back and updates. `lookahead` keeps a fixed placement. To try it, set `entry.type` to `"lookahead"`, remove `entry.placement` and omit top-level `initial` and `placements`. Use a separate checkpoint path.

| Prompt batch | Bulk sampling version | Lookahead sampling version | Version before update |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 1 | 1 | 0 | 1 |
| 2 | 2 | 1 | 2 |

Lookahead completes `sample` for batch 1 before updating on batch 0. The foreground reward exchange ensures all ranks reach that boundary. `finish` for batch 1 can run during the update. The entry waits for all ranks before sampling with updated weights.

`finish` is an ordinary coroutine. Reading an unsharded policy there can observe different versions between calls. Put reads that require a stable version in `sample`. Concurrent sharded inference and training on intersecting ranks also require consistent collective order. The shard scheduler orders batched forwards, while backward and optimizer collectives run separately. Use disjoint ranks or sequence these phases.

Checkpoints save the policy, completed step, input size, prompt count, seed and rollout config fingerprint. Resume with `--update 'entry.checkpoint.resume=true'` and increase `entry.steps` if needed. Keep the same input order and recipe. Lookahead discards in-flight work and resamples after restart. Earlier FC2 rollout checkpoints lack the new plan field. When migrating a recipe, move `entry.candidates`, `entry.reward` and `entry.dynamics.sampler` under `entry.rollout` and start a new checkpoint path.
