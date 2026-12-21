# FC2

`flow_control.fc2` runs ordinary coroutine programs with one asyncio loop and one device thread per rank. Launch one rank per GPU, or run the whole job on CPU for tests. The Pydantic `Runtime` owns named actors. Each actor owns resources that must survive a call, such as a model or optimizer.

See the [runtime](runtime.md) for actors, device methods, calls between ranks and their contracts, the [design decisions](decisions.md) for state ownership and recovery guarantees, and [rollout training](rollouts.md) for Bulk, Lookahead, NFT and GRPO.

See [image serving](serving.md) for native and OpenAI Images requests and [runtime telemetry](telemetry.md) for low-overhead counts, batch sizes and timings.

## FLUX.1 LoRA SFT

Run from the repository root with access to `black-forest-labs/FLUX.1-dev`. The [examples](../../examples/fc2/) use two captioned images and 256 × 256 crops.

### Train online

```sh
uv run flow-control fc2 examples/fc2/online.jsonc
```

`entry.data` selects a source. Its `open()` yields a sized `Reader` with async `get(index)`. `entry.processor` pairs an image task with a model preset. `TextToImageProcessor` chooses the caption, trigger words and negative prompt. `Flux1Preset` resolves `t5`, `clip` and `vae` by name and handles the resolution buckets, embeddings, latent layout and image decoding. Set `processor.preset.t5` to `"text"` to bind an actor called `text`.

```jsonc
{
  "data": {"type": "plain_directory", "path": "examples/fc2/images"},
  "processor": {
    "task": "t2i",
    "preset": {"type": "flux1", "preferred_resolutions": [[256, 256]]}
  }
}
```

### Encode once and train from cache

```sh
uv run flow-control fc2 examples/fc2/preprocess.jsonc
uv run flow-control fc2 examples/fc2/cached.jsonc
```

`Preprocess` and online `Steps` both map `processor.prepare_training_row` over the raw source. Choose a fresh output directory for `Preprocess`. After all writes succeed it publishes the directory cache with the processor and encoder settings. `CacheSource` reads prepared rows from directory, packed and LMDB caches. A cached training entry omits `processor` and needs only the policy actor.

```jsonc
{
  "actors": {"policy": {"type": "flux1", "variants": {"default": {"type": "lora", "rank": 16}}, "learn": {}}},
  "entry": {
    "type": "steps",
    "data": {"type": "cache", "path": "runs/fc2/cache"},
    "dynamics": {"type": "sft", "dit": "policy"},
    "steps": 2, "batch": 2, "micro_batch": 1
  }
}
```

```mermaid
flowchart LR
    PlainDirectorySource --> prepare_training_row
    prepare_training_row -->|online| Steps
    prepare_training_row --> Preprocess --> CacheSource --> Steps
    Steps -->|ordered microbatches| SFT
    SFT -->|velocity, backward, step| Flux1DiT
    Steps -->|training_state| Flux1DiT
```

`Steps` prefetches up to `concurrency` sample coroutines per rank and consumes results in index order. The application loop runs the processors. Worker threads handle blocking filesystem calls and image codecs. Preprocessing and validation use the same loop with bounded concurrency.

`Steps` is the training entry. Its `batch` counts global examples per optimizer update. A short tail uses its actual count. `Steps.micro_batch` bounds examples sharing one backward on each rank. An actor's `micro_batch_size` bounds requests in a device call, including branches such as CFG. To batch two compatible forwards, set both the training microbatch and the policy's limit to two.

### Resume a checkpoint

```sh
uv run flow-control fc2 examples/fc2/cached.jsonc \
  --update 'entry.checkpoint.resume=true' --update 'entry.steps=3'
```

`steps` is the target total. With a checkpoint path, the first completed step after `checkpoint.seconds` (default 1800) and the final step save the model's mutable weights including EMA, optimizer, scheduler and committed step. A single-rank `.pt` file is atomically replaced. A directory selects DCP. Reuse the same base weights, data and dynamics. The recorded declarations and batch plan cannot detect files changed in place.

`resume: true` continues the snapshot committed last and starts at step 0 when there is none, so a requeued job can keep its first config. A path resumes that `.pt` file or snapshot directory.

### Keep reference snapshots

```jsonc
{
  "checkpoint": {
    "path": "runs/fc2/checkpoints",  // "$auto": checkpoints/ in the directory of entry.run
    "checkpoint_interval": 500  // step_0000500, step_0001000, ... and the target step
    // "max_checkpoints": 5,  // archival directories kept; 0 keeps all
    // "seconds": 1800,       // rolling slots a and b; 0 disables them
    // "resume": false        // true, or the path of one snapshot
  }
}
```

A checkpoint directory holds one DCP directory per snapshot, in three tiers. **Rolling** snapshots bound the work a killed job loses: slots `a` and `b` alternate on the leader's clock. **Archival** snapshots `step_<7 digits>` are the reference points of a run, saved every `checkpoint_interval` steps (default 0, none) and at the target step. The **final** snapshot `step_<7 digits>_final` marks a run that reached its target. Rotation never removes it and `resume: true` never picks it. Without archival saves the target step also goes to the rolling slot, so a longer run can continue it.

`latest.json` names the rolling or archival snapshot that was committed last. `flow_control.fc2.checkpoints.manifest.snapshots(root)` lists every committed snapshot of a root with its step and tier.

Epoch order comes from the Steps seed. The sample key, epoch and purpose determine each random draw. For bitwise GPU comparisons, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before launch and `torch.use_deterministic_algorithms(True)` before running either program.

### Sample with a snapshot

```jsonc
{
  "entry": {
    "type": "inference",
    "checkpoint": "runs/fc2/checkpoints"  // a root: its newest snapshot. Or one snapshot directory, or a .pt file
  }
}
```

The policy declares the `loader`, `trainable` and `variants` it was trained with. `learn` can be left out. `flow_control.fc2.checkpoints.weights.load_snapshot` replaces the trainable parameters, EMA weights and other variant copies on every rank that hosts the actor, sharded or not, whichever layout the training run had, and refuses a snapshot of another declaration. Each forward runs on the old or on the new weights. A program that calls it in a running job first awaits the sampling it has in flight on that actor.

### Compare LoRA variants

```sh
uv run flow-control fc2 examples/fc2/validation.jsonc
```

The [validation example](../../examples/fc2/validation.jsonc) reads cached conditions and enables the VAE only during previews. It sets `t5` and `clip` to `null` in the preset because the cache already contains the embeddings. For raw requests, `InlineSource` supplies JSON rows and defaults each key to its position. `prepare_inference_row` adds conditions while preserving extra row fields. Both paths use `initialize_latents` and `decode_output` on the selected processor. Each sample key gets the same initial noise across steps and variants. A preview runs after an optimizer update and writes one PNG per sample under `output/step_XXXXXXX/<variant>/`.

`validation.every` counts optimizer updates for `steps` and prompt batches for rollout entries. Set `at_start: true` to include the starting or resumed weights. Set `same_seed: false` to vary the noise between steps while keeping it fixed across variants. Training and validation can read overlapping LMDB caches with independent source orders and `data.limit` settings.

Rollout entries score previews with their rollout scorers by default. Set `validation.reward` to a scorer list to override them or to score previews under `steps`. Use `false` to skip scoring. The first listed variant logs its statistics under `val/` and each additional variant under `val/<variant>/`. The log step counts completed optimizer updates.

FC1 drew each variant separately. FC2 draws them in one pass, so the timing and preview limit apply to the whole pass.

- Under `profile/validation/`, `validating_elapsed_s` and `validating_items_per_s` cover all variants together. Each rank counts the samples it drew.
- A numeric `log_images` caps previews sent to the run's sinks in alphabetical variant order, then by row index. With two rows and variants `["default", "base"]`, a limit of two reports both `base` images. Use `true` (the default) to compare every variant. The limit leaves the PNG files and reward statistics unchanged.

Replace `validation.data` and `validation.processor` with the following fields to use a raw prompt. Place the two text encoders in the validation phase.

```jsonc
{
  "data": {
    "type": "inline",
    "data": [{"key": "sunset", "prompt": "A meadow at sunset", "image_size": [512, 512]}]
  },
  "processor": {"task": "t2i", "preset": "flux1"}
}
```

Select variants on the policy actor.

```jsonc
{
  "type": "flux1",
  "variants": {
    "default": {"type": "lora", "rank": 16, "alpha": 8},
    "ema": {"type": "ema", "of": "default", "decay": 0.999}
  },
  "learn": {"optimizer": {"type": "adamw", "lr": 0.0005}}
}
```

`base` selects the original weights. `Sampling.variant` selects a slot, including aliases, for one trajectory. The DiT resolves aliases before batching by slot and gradient mode. Each checkpointed block captures the slot used for its forward. One backward can recompute several different branches. The actor owns the optimizer and EMA state across residency changes.

Set `trainable: true` on the actor to train the base. A `full` variant can clone a whole model using `of`, or supply its own `loader`. It defaults to frozen and accepts `trainable: true`. A prediction leaf can override the sampling variant. For example, an Ideogram 4 policy can use an independent image-only model for the negative branch.

```jsonc
{
  "variants": {
    "uncond": {"type": "full", "loader": {"pretrained_model_id": "path/to/uncond"}}
  }
}
```

Use `{"type":"cfg","scale":3,"negative_condition":"positive","negative":{"type":"model","variant":"uncond"}}` as the prediction. `Ideogram4DiT` uses the origin of the weights to omit the text tokens on this branch, including through aliases and EMA. Its default `loader` and `uncond` variant are the two transformers of the weight-only fp8 release, dequantized to `loader.dtype` as they load (`ModelLoader.dequantize`); the `ideogram4` preset binds `ideogram4_encoder` and `ideogram4_vae`.

## Deployment

### Run two ranks

```sh
uv run torchrun --standalone --nproc-per-node=2 --module flow_control.scripts.cli fc2 examples/fc2/sharded.jsonc
```

The [sharded example](../../examples/fc2/sharded.jsonc) runs an entry on every rank. Both ranks train the same FSDP2 policy. Rank 0 hosts T5 and CLIP, rank 1 hosts the VAE. The single validation prompt drives sampling on rank 0 while rank 1 still serves sharded forwards and decodes the result.

```jsonc
{
  "sharded": ["policy"],
  "initial": "fit",
  "placements": {
    "fit": {"policy": "train", "clip": {"ranks": [0]}, "t5": {"ranks": [0]}, "vae": {"ranks": [1]}},
    "draw": {"policy": "sample", "clip": {"ranks": [0]}, "t5": {"ranks": [0]}, "vae": {"ranks": [1]}}
  }
}
```

### Run one entry on two GPUs

```sh
uv run torchrun --standalone --nproc-per-node=2 --module flow_control.scripts.cli fc2 examples/fc2/inference.jsonc
```

The [inference example](../../examples/fc2/inference.jsonc) sets `entry_ranks` to `[0]`. Rank 0 runs the source, processor and image writer alongside T5 and CLIP. Rank 1 hosts the VAE. Both GPUs participate in every sharded DiT forward, even when rank 0 issues all sampling requests.

[Runtime](runtime.md) defines entry ranks, meshes and placements, and how ranks stay in step.

`seed_checkpoint` points to a shared directory. On the first run, the first mesh rank builds and writes a complete seed on CPU. Allow host RAM and disk space for the full model. Each rank builds the matching meta skeleton, installs slots and recomputation, shards blocks then the root, calls `to_empty` and loads its shard before constructing AdamW. Use a fresh seed path when changing the model or variants.

By default, FSDP2 accumulates gradients locally and finalizes reduction once after the last backward. This can cost more memory. Different replicas can use different numbers of forwards. To overlap reduction with the final backward, set `learn.grad_forwards_per_backward` to a fixed count. The actor checks physical differentiable forwards, including padding and excluding block recomputation. A local count check cannot guarantee compatible trainable parameters and collective order across replicas. Leave it unset for variable graphs.

The actor exposes `state_dict()` and `load_state_dict()` on the device thread. DCP stages the snapshot synchronously on the device thread. The entry retains the upload future and joins it before another save or exit. Every rank takes the directory of a save from the entry leader. DCP's coordinator writes the snapshot's `header.json`, then `.metadata`, which commits the directory, and only then moves `latest.json` and removes archival directories beyond `max_checkpoints`. A rolling save writes the slot `latest.json` does not name. Resume with `--update 'entry.checkpoint.resume=true' --update 'entry.steps=3'`. A fresh process reconstructs the same frozen base from the seed before loading the mutable state.

## Rows and samplers

`Row` is a read-only mapping. Derive branches with `row | changes` and select fields with `row.pick(*keys)`. Nested dictionaries become rows and sequences become tuples. Borrow tensor storage without mutating it in place.

```python
from flow_control.fc2.models import Sampling

sample = Sampling.model_validate({
    "dit": "policy",
    "sampler": {"type": "grid", "steps": 12, "transition": {
        "type": "euler", "prediction": {"type": "cfg", "scale": 2}
    }},
})
# Inside a program, with a prepared row and packed initial noise
result = await sample(row | {"noisy_latents": noise})
latents = result["latents"]
```

FLUX.1 consumes packed `[1, tokens, 64]` latents, pixel `image_size`, `prompt_embeds` and `pooled_prompt_embeds`. Enable `processor.save_negative` when using negative CFG or SFT conditioning dropout. `Sampling.project` selects fields from the row once for the whole trajectory. A prediction that reads another input declares it in `extra_inputs`. `start(velocity)` creates an async callable for each trajectory or branch, keeping momentum history local to that call.

## Extension points

| Registration | Responsibility |
|---|---|
| `actor_registry`, `entry_registry` | Resource lifecycle on `Actor` and application control in `Entry.main` |
| `scorer_registry`, `judge_registry` | [Scoring and pairwise preference programs](llm.md) that can share actor resources |
| `rollout_dynamics_registry` | Policy-specific sampling and update functions used by both rollout schedules |
| `source_registry` | `BaseSource.open` yields a sized `Reader` with async indexed access |
| `task_registry`, `preset_registry` | `BaseProcessor` defines training preparation, inference preparation, latent initialization and decoding. `BasePreset` supplies the operations specific to a weight release |
| `sampler_registry`, `transition_registry`, `prediction_registry` | Compose trajectory, step and velocity programs with the same async callable interface |

A new DiT actor implements `build_model`, `condition_keys` and `forward_batch`. Use `ModelLoader` to build the real model and its meta skeleton. The runtime has no knowledge of row keys, sampler stages or training steps.
