# Rollout training

The [NFT](../../examples/fc2/nft.jsonc) and [GRPO](../../examples/fc2/grpo.jsonc) jobs use the same pointwise brightness reward. Run them from the repository root with access to FLUX.1-dev.

```sh
uv run flow-control fc2 examples/fc2/nft.jsonc
uv run flow-control fc2 examples/fc2/grpo.jsonc
```

## Who owns a prompt?

One step reads `entry.prompts` distinct rows, the same on every entry. With `prompt_sampling` `chunked` (default) they are the next rows of `entry.plan`'s order, one pass after another, so a batch's prompts are adjacent in cost. `independent` draws a fresh seeded random subset for every batch. Each prompt occurrence belongs to one entry rank, round-robin. That rank prepares its conditions once and calls the [program](../../flow_control/fc2/rollouts/base.py). The program controls fan-out within a group. Model calls follow actor placement.

- `run(prompt, *, seed, sample_one, processor, sampled)` returns the rows to rank and train. Each carries a scalar or tuple `reward`. Keep temporary samples, scores and image tasks in local variables.
- `sample_one(row, *, seed, sampler, variant=None)` initializes noise and calls the dynamics. Give each candidate a distinct seed. The input row, sampler and variant can differ across calls.
- Call `sampled()` once the rest of this prompt's work may overlap a policy update. It releases a sampling slot immediately. Omit the call to keep the slot and the policy version until `run` returns.
- `advantages(batch)` runs on the gathered numeric columns. Each entry computes the same global result and attaches its own slice.

Each entry rank admits up to `entry.concurrency` prompts at a time for sampling. `entry.max_in_flight` bounds all unfinished prompt programs on that rank, including scoring of every batch in flight in Lookahead. It defaults to twice `concurrency`, and in Lookahead to `rollout_lookahead + 1` times `concurrency` when that is more. A vision client can separately limit simultaneous HTTP requests per endpoint.

`NftDynamics` samples the `old` variant by default and can delegate the entire sampler. It re-noises endpoints and reads the teacher at update time. `GrpoDynamics` samples on the entry's own rank, so the policy must be awake there while sampling. It records each stochastic step with its log probability and the transition that drew it, which replays the step at update time. `rollout_storage_device` (default `cpu`) keeps the recorded steps and conditions in host memory until then. The program can select different SDE settings on different calls.

## Built-in programs

`pointwise` starts decoding and scoring each candidate as soon as its sample arrives. `round_robin` starts a game as soon as both images are ready. Both programs call `sampled()` after the last draw and return rows in draw order. `reward` accepts an image reward actor name, one scorer, or a list of scorers. `pointwise` needs at least one scorer and `round_robin` none. A component's weight controls its contribution to the estimate. See [LLM clients and rewards](llm.md) for vision setup.

A scorer's label is its `name`, else the actor's name for an actor scorer, else its type tag. Two scorers of one program cannot share a label. A scorer with one component logs it under its label, one with several as `<label>/<component>`.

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

Each candidate meets `opponents / 2` neighbors on either side of a random cycle, seeded per step and prompt, so here its two neighbors. Omit `opponents` for all pairs. With both orders enabled, the preference for A is `(p(A,B) + 1 - p(B,A)) / 2`. A candidate's win rate is `(0.5 + wins) / (games + 1)`: a tie with itself counts as half a game, so over all pairs it is the mean of the win matrix with 0.5 on the diagonal. The win rate precedes the optional pointwise columns. `VisionJudge.prepare` encodes each image once per group.

A recorder in the context variable `reward_requests` of `rewards/base.py` stamps the reward requests of the prompt program it is set around (`on_submit` returns an index, `on_done` takes it). `score_all` records each scorer call and `preference` each judge order as one request, so a game with `swap_orders` is two. A custom program that calls a scorer or judge directly wraps the call in `recorded`. FC1 recorded only remote requests; FC2 records every call, including those an actor scorer serves from a local model.

## Custom programs

Register a frozen `BaseRolloutProgram` with `rollout_registry` and load the module through `imports`. For example, a program can sample a base anchor once per prompt and train only on the policy candidate. Global normalization lets a prompt with a single candidate contribute a signal.

```python
import asyncio
from collections.abc import Callable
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
class AnchoredRolloutProgram(BaseRolloutProgram):
    type: Literal["anchored"] = "anchored"
    judge: Judge
    advantage: GlobalAdvantage = GlobalAdvantage()

    async def run(
        self, prompt: Row, *, seed: int, sample_one: SampleOne,
        processor: BaseProcessor, sampled: Callable[[], None],
    ) -> list[Row]:
        async with asyncio.TaskGroup() as tasks:
            draw = tasks.create_task(sample_one(prompt, seed=seed, sampler=self.sampler))
            base = tasks.create_task(sample_one(
                prompt, seed=rollout_seed(seed, "anchor"), sampler=self.sampler, variant="base"
            ))
        sampled()
        candidate, anchor = draw.result(), base.result()
        a, b = await asyncio.gather(decoded(candidate, processor), decoded(anchor, processor))
        return [candidate | {"reward": await preference(self.judge, a, b)}]
```

## Advantage and update

The entries exchange their numeric tables with `world.entries.gather`. A prompt group can return zero or more rows. At least one training row must be returned across the batch. Images, latent tensors and GRPO trajectories stay local during this exchange.

| `rollout.advantage.type` | Calculation |
|---|---|
| `per_prompt` (default) | Combine columns by weight, subtract each prompt's mean and divide by the standard deviation of the combined rewards across the whole batch. Set `use_global_std` to false for each prompt's own standard deviation. |
| `global` | Standardize the weighted sum over the batch. |
| `gdpo` | Standardize each column within each prompt, combine by weight and standardize over the batch. The two examples explicitly select this to retain the original FC2 convention. |

Each standard deviation uses population variance and adds `eps` (default 0.0001). FC1's `advantage`, `use_global_std` and `eps` options of `pointwise` and `round_robin` move into the estimator: `"advantage": "gdpo"` stays as it is, and `"advantage": "per_prompt", "use_global_std": false, "eps": 0.01` becomes `"advantage": {"type": "per_prompt", "use_global_std": false, "eps": 0.01}`.

A custom estimator can declare `fields` or a program can override `advantage_fields` to include numeric scalar row fields. They travel with the rewards as float32 columns, where FC1 gathered any Python value. Its `Advantages` holds one value per returned row and optional loss weights of the same shape in [0, 1]; other loss weights are rejected.

A step trains on one prompt batch in `num_inner_epochs` passes (default 1). Each pass reorders the candidates with a seeded permutation and expands every candidate into its training rows again: an endpoint objective draws fresh timesteps, GRPO replays a rollout's stochastic steps in trajectory order. A candidate's rows stay together. An optimizer update takes the next `train_batch_size` rows of the pass (default 4), counted over all entries, and the last update of a pass takes what is left. `rollout_update` in [plan.py](../../flow_control/fc2/training/plan.py) derives the order from the seed, the step, the pass and the candidates' keys, so it does not depend on how many entries share the batch.

An update's objective is the mean of `loss_weight * loss` over its training rows on all entries. Every training row of a candidate (an endpoint timestep, a replayed step) carries the candidate's full `loss_weight`. An advantage of zero can still produce a reconstruction or KL gradient. Zero-weight rows remain in the statistics, hold their place in the order, count in their update's denominator and skip the training forward. Omit an opponent from the returned rows to exclude it from all of these. An update whose rows all have zero weight still takes an optimizer step, which can apply momentum or weight decay.

`micro_batch` limits rows sharing one backward per entry. The entries exchange how many rows each candidate expands to, so every entry runs the same backward rounds in every update, whichever entry holds the rows. A replica with no work in a round participates through one minimal zero-gradient forward. Use the default deferred gradient reduction for variable forward counts.

`entry.steps`, the committed step of a checkpoint, `policy_version` and `validation.every` count prompt batches. Metrics are logged against the count of completed optimizer updates: `rollout/*` at the count before a batch trains and `train/*` once per update. A checkpoint stores that count beside the step, so a resumed run continues the axis.

## Scheduling and recovery

`bulk` waits for the sampling placement to be ready, completes all programs inside it, switches back and updates. `lookahead` keeps a fixed placement and samples `entry.rollout_lookahead` batches ahead (N, default 1): it samples batch k + N before it waits for the rewards of batch k, so N batches score while one trains. To try it, set `entry.type` to `"lookahead"`, remove `entry.placement` and omit top-level `initial` and `placements`. Use a separate checkpoint path.

| Prompt batch | Bulk sampling version | Lookahead sampling version, N = 1 | N = 2 | Version before update |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 |
| 1 | 1 | 0 | 0 | 1 |
| 2 | 2 | 1 | 0 | 2 |
| 3 | 3 | 2 | 1 | 3 |

Batch k is sampled by version `max(start, k - N)`, where `start` is the step the run starts or resumes from. Its rows carry that as `policy_version`. N = 0 is the schedule of `bulk` under one placement.

Lookahead starts batches 0 to N before updating on batch 0, and batch k + N before updating on batch k. Each rank waits for every local program of the new batch to signal or return, then joins the reward exchange of batch k. Scores of the N batches ahead can still be in flight during the update. The entry waits for all ranks before sampling with updated weights.

Validation runs between two updates, so with N > 0 it overlaps those scores: the programs in flight call the scorers, judges and LLM clients bound under `entry.rollout` and decode with the processor's VAE. `validation.placement` must keep each of them awake on every rank where the job's `initial` placement has it. `LookaheadRollouts.batches` raises otherwise, before the first launch.

After `sampled()`, further policy reads can observe different versions between calls. Finish any reads that require stable weights before signaling. The [runtime](runtime.md) orders sharded forwards with mesh-wide backward and optimizer operations. The program still owns the choice of policy version.

Checkpoints save the policy, completed step, input size, prompt count, seed and fingerprints of the prompt order and rollout config. Resume with `--update 'entry.checkpoint.resume=true'` and increase `entry.steps` if needed. Keep the same input order and recipe. Lookahead discards the batches in flight and samples each of them again from the committed step, with the restored weights. Earlier FC2 rollout checkpoints lack the new plan field. When migrating a recipe, move `entry.candidates`, `entry.reward` and `entry.dynamics.sampler` under `entry.rollout` and start a new checkpoint path.
