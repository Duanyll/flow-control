# FC2

`flow_control.fc2` runs ordinary coroutine programs on one asyncio loop per process with a local CPU or CUDA device. The Pydantic `Runtime` owns named actors. Each actor owns resources that must survive a call, such as a model or optimizer.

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

Epoch order comes from the Steps seed. The sample key, epoch and purpose determine each random draw. For bitwise GPU comparisons, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before launch and `torch.use_deterministic_algorithms(True)` before running either program.

### Compare LoRA variants

```sh
uv run flow-control fc2 examples/fc2/validation.jsonc
```

The [validation example](../../examples/fc2/validation.jsonc) reads cached conditions and enables the VAE only during previews. It sets `t5` and `clip` to `null` in the preset because the cache already contains the embeddings. For raw requests, `InlineSource` supplies JSON rows and defaults each key to its position. `prepare_inference_row` adds conditions while preserving extra row fields. Both paths use `initialize_latents` and `decode_output` on the selected processor. Each sample key gets the same initial noise across steps and variants. A preview runs after an optimizer update and writes one PNG per sample under `output/step_XXXXXXX/<variant>/`.

For example, replace `validation.data` and `validation.processor` with the following fields to use a raw prompt. Place the two text encoders in the validation phase.

```jsonc
{
  "data": {
    "type": "inline",
    "rows": [{"key": "sunset", "prompt": "A meadow at sunset", "image_size": [512, 512]}]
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

The mesh spans the whole torchrun world. All ranks must supply the same configuration and use the same device kind. A string placement wakes an actor on every rank. A rank list places independent copies on a subset. Calls prefer a local copy and otherwise rotate through the allowed ranks. Single-process runs skip process groups, sockets and shard coordination.

`seed_checkpoint` points to a shared directory. On the first run, rank 0 builds and writes a complete seed on CPU. Allow host RAM and disk space for the full model. Each rank builds the matching meta skeleton, installs slots and recomputation, shards blocks then the root, calls `to_empty` and loads its shard before constructing AdamW. Use a fresh seed path when changing the model or variants.

| Communication | Owner and ordering |
|---|---|
| NCCL on GPU, Gloo on CPU | Model mesh. Every sharded launch reaches each rank once, including ranks with empty batches. The DiT aligns the actual forwards and their backward dependencies. |
| Gloo `fc2.control` | Foreground entry decisions, placement boundaries, synchronous seed loading and training progress. Awaiting a boundary leaves the device thread available to peers. |
| Gloo `fc2.checkpoint` | Lazily created on the first distributed restart or save. Background DCP collectives may overlap foreground decisions. |
| TCP in the trusted torchrun job | Exported coroutine calls and notifications for sharded batches. Rank 0 orders sharded launches. Each participant takes matching local requests, keeping tensors and autograd graphs local to the requester. |

A training step and preview in the two-rank example run in this order.

1. At startup the default group provides the model mesh. The control group coordinates seed loading and exchanges TCP endpoints before either entry runs.
2. Ranks queue local requests by actor, method and key. When a batch fills or its timer expires, the rank proposes a launch to rank 0. Rank 0 dispatches one key to all ranks and waits for acknowledgements before dispatching another. Each rank consumes its oldest matching batch, even a partial batch, or supplies an empty list. Batch numbers let rank 0 skip announcements that a previous launch already served.
3. `Flux1DiT` groups local inputs by shape, reduces the maximum number of groups over the model mesh and pads missing forwards. Each training microbatch ends with a control barrier before backward. After the last backward, entries average the loss on the control group and step the optimizer.
4. Rank 0 broadcasts the time-based save decision on the control group. All ranks save the final step unconditionally. The checkpoint group can still be writing when validation begins.
5. Entries drain outstanding peer tasks and exchange placement names on the control group. Each rank applies the placement locally and joins a second barrier. With only one prompt, rank 1 reaches the return boundary early. Its Gloo wait runs in a worker thread so the event loop and device can still serve rank 0's sharded sampling calls and VAE decode. The entries switch back together.

DCP stages the snapshot synchronously on the device thread. The entry retains the upload future and joins it before another save or exit. The writer alternates between two slots, updating `latest.json` only after all shards succeed. Resume with `--update 'entry.checkpoint.resume=true' --update 'entry.steps=3'`. A fresh process reconstructs the same frozen base from the seed before loading the mutable state.

## Programs and actors

The CLI loads [plugins](../overview/config-plugins.md) from `imports`. In Python, load any plugins and register builtins before validating a JSON configuration.

```python
from flow_control.fc2 import Runtime, register_builtins
from flow_control.utils.config import load_config_file
from flow_control.utils.registry import load_plugins

values = load_config_file("examples/fc2/cached.jsonc")
load_plugins(values.get("imports", []))
register_builtins()
runtime = Runtime.model_validate(values)
loss = Runtime.model_validate_json(runtime.model_dump_json()).run()
```

A program stores actor names. Loading validates bindings before allocating resources. Two fields with the same name resolve to one instance. Two actor declarations own independent private state even when constructed from the same Python object.

```python
from typing import Literal
from flow_control.fc2.runtime import (
    Actor, ActorName, Entry, actor_registry, entry_registry, op, rpc,
)

@actor_registry.register("scale")
class Scale(Actor):
    type: Literal["scale"] = "scale"
    factor: float = 2

    @op
    def multiply(self, x: float) -> float:
        return x * self.factor

    @rpc
    async def apply(self, x: float) -> float:
        return await self.multiply(x)

@entry_registry.register("demo")
class Demo(Entry):
    type: Literal["demo"] = "demo"
    scale: ActorName[Scale]

    async def main(self) -> float:
        return await self.scale.get().apply(3)
```

```mermaid
sequenceDiagram
    participant D as Device thread
    participant L as asyncio loop
    D->>D: load, wake
    D->>L: Entry.main()
    L->>L: await actor.apply(x)
    L->>D: await actor.multiply(x)
    D-->>L: result after launch
    L-->>D: return after child cleanup
    D->>D: close in reverse load order
```

- Use a normal `async def` for composition. `@rpc` also exports the method for local `await current().invoke(name, method, ...)`. The receiver applies its optional input projection, moves selected tensors to the actor device and rejects tensors with autograd history. The caller can supply a serializable program.
- Use `@op` for synchronous device code. Both threads share a CUDA stream. An op returns device tensors as soon as work launches. Use `await host(tensor)` for a CPU value. Keep training forwards, gradients and optimizer updates local.
- `@op.batch(limit="micro_batch_size")` turns a method taking `(mode, list[Item])` into an awaitable taking `(mode, item)`. Each actor, method and mode has a FIFO. A full batch runs immediately. A partial batch becomes eligible after `batch_wait_seconds` (default 1 ms) from first consideration by the device thread. The method can split by shape and must restore request order.
- Without `initial`, every actor wakes in its default use. For explicit phases, declare e.g. `"initial": "fit", "placements": {"fit": {"policy": "train"}, "draw": {"policy": "sample"}, "idle": {}}`. Join outstanding actor calls and finish gradient updates before `await switch("draw")`. A sampling policy parks optimizer state on CPU. Omitted actors sleep. The application owns synchronization and any tensors it retains across switches.

`@rpc(on="dit", inputs="project")` on a program selects the actor through its `dit` field. The sender projects inputs before moving tensors. The receiver looks up the exported method, rebuilds the program with Pydantic and executes its body locally. Only registered program types available on both ranks are supported. The wire format uses JSON and CPU-staged safetensors. Use it within a trusted job on a private network. A sampler sends its trajectory once, and creates its branch closures on the receiving rank.

Use `@op.batch(limit="micro_batch_size", sharded=True)` for model calls requiring participation on every shard. Use string, integer or tuple keys that can round-trip through JSON. When the actor is sharded, even a process with no local request must keep serving until all entries reach the same boundary. Use `async with current().placement(name)` in each entry to switch for a phase and return to the previous placement.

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
| `source_registry` | `BaseSource.open` yields a sized `Reader` with async indexed access |
| `task_registry`, `preset_registry` | `BaseProcessor` defines training preparation, inference preparation, latent initialization and decoding. `BasePreset` supplies the operations specific to a weight release |
| `sampler_registry`, `transition_registry`, `prediction_registry` | Compose trajectory, step and velocity programs with the same async callable interface |

A new DiT actor implements `build_model`, `condition_keys` and `forward_batch`. Use `ModelLoader` to build the real model and its meta skeleton. The runtime has no knowledge of row keys, sampler stages or training steps.
