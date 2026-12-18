# Rollout training

The [NFT](../../examples/fc2/nft.jsonc) and [GRPO](../../examples/fc2/grpo.jsonc) jobs use the same entry, data source, text-to-image processor and scalar image reward. Run them from the repository root with access to FLUX.1-dev.

```sh
uv run flow-control fc2 examples/fc2/nft.jsonc
uv run flow-control fc2 examples/fc2/grpo.jsonc
```

The examples maximize mean pixel brightness to exercise the complete training path. Replace `BrightnessReward` with an `ImageReward` actor for a task-specific objective. Its `score` coroutine receives one decoded image in BCHW format in [0, 1] and returns a scalar tensor. Export the coroutine with `@rpc` when placing the actor on another rank.

## Batch and update

One step consumes `prompts` consecutive input rows, wrapping at the end of the source. It samples `candidates` images per prompt, starting from independently seeded noise. The global batch size is their product. Each update advances any epoch-based EMA once. `micro_batch` controls the maximum candidates sharing a backward per training rank. Each actor can choose a different limit for device batches.

The entry distributes candidates round-robin across entry ranks and reuses each local prompt's conditioning. Entries exchange only scalar rewards for the advantage calculation. A prompt group's scores are standardized together, then standardized over the global batch. A replica with an empty training round uses one zero-weight example to participate in gradient synchronization. If it has no candidates during the entire step it samples one extra example, excluded from scoring statistics and loss.

- `NftDynamics` samples with the `old` variant. It re-noises each endpoint at one logit-normal timestep and compares the current velocity with the old teacher and, when `kl_beta` is positive, the reference. The old teacher is read at update time.
- `GrpoDynamics` keeps the trajectory local to the rank performing the update. It records stochastic Euler steps and their log probabilities and replays them with gradients. The policy must be available locally during sampling.

## Scheduling and recovery

`bulk` completes all sampling and scoring inside the requested `placement`, switches back and updates. The examples put the text encoders and VAE to sleep during training.

`lookahead` keeps a fixed placement. To try it with the NFT example, set `entry.type` to `"lookahead"`, remove `entry.placement`, and omit the top-level `initial` and `placements` so every actor stays resident. Use a separate checkpoint path. The scoring actors must be independent of the policy being updated.

| Prompt batch | Bulk sampling version | Lookahead sampling version | Version before update |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 1 | 1 | 0 | 1 |
| 2 | 2 | 1 | 2 |

The version counts completed updates. Lookahead samples batch 1 before updating on batch 0, so scoring batch 1 can run during that update. Entries finish reading the policy before the update starts. They wait for each other before sampling with the updated model.

Both schedules save the policy and the committed step with the batch plan. Resume with `--update 'entry.checkpoint.resume=true'` and increase `entry.steps` if necessary. Keep the same input ordering, actors and recipe. An interrupted lookahead run discards pending scores and samples its next batch again with the restored policy. The resulting trajectory may differ from an uninterrupted run.
