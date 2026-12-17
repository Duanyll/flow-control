# FC2

`flow_control.fc2` runs ordinary coroutine programs on one asyncio loop with a single local CPU or CUDA device. The Pydantic `Runtime` owns named actors. Each actor owns resources that must survive a call, such as a model or optimizer.

## FLUX.1 LoRA SFT

Run from the repository root with access to `black-forest-labs/FLUX.1-dev`. The [examples](../../examples/fc2/) use two captioned images and 256 × 256 crops.

### Train online

```sh
uv run flow-control fc2 examples/fc2/online.jsonc
```

The `entry.data` subtree pairs a task with a preset. The preset resolves `t5`, `clip` and `vae` by name. For example, set `preset.t5` to `"text"` to use an actor called `text`.

```jsonc
{
  "type": "map",
  "source": {"type": "plain_directory", "path": "examples/fc2/images"},
  "transform": {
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

`Preprocess` uses the same `MapRows` subtree with just the encoders. Choose a fresh output directory. A successful run publishes an index with the transform and encoder settings. The training job needs only the policy actor.

```jsonc
{
  "actors": {"policy": {"type": "flux1", "learn": {"tune": {"type": "lora", "rank": 16}}}},
  "entry": {
    "type": "train",
    "data": {"type": "cache", "path": "runs/fc2/cache"},
    "dynamics": {"type": "sft", "dit": "policy"},
    "scheme": {"type": "steps", "steps": 2, "batch": 2, "micro_batch": 1}
  }
}
```

```mermaid
flowchart LR
    Images --> MapRows
    MapRows -->|online| SFT
    MapRows --> Preprocess --> Cache --> SFT
    Steps -->|ordered microbatches| SFT
    SFT -->|velocity, backward, step| Flux1
    Steps -->|training_state| Flux1
```

`Steps.batch` counts examples per optimizer update. A short tail uses its actual count. `Steps.micro_batch` bounds examples sharing one backward. An actor's `micro_batch_size` bounds requests in a device call, including branches such as CFG. To batch two compatible forwards, set both the training microbatch and the policy's limit to two.

### Resume a checkpoint

```sh
uv run flow-control fc2 examples/fc2/cached.jsonc \
  --update 'entry.scheme.checkpoint.resume=true' --update 'entry.scheme.steps=3'
```

`steps` is the target total. With a checkpoint path, the first completed step after `checkpoint.seconds` (default 1800) and the final step atomically replace one file. It holds LoRA parameters, optimizer, scheduler and the committed step. Reuse the same base weights, data and dynamics. Restoring checks the batch plan and adapter structure. A same-size dataset replacement can pass those checks.

Epoch order comes from the scheme seed. The sample key, epoch and purpose determine each random draw. For bitwise GPU comparisons, set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before launch and `torch.use_deterministic_algorithms(True)` before running either program.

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

- Use a normal `async def` for composition. `@rpc` also exports the method for local `await current().invoke(name, method, ...)`. The receiver applies its optional input projection, moves selected tensors to the actor device and rejects tensors with autograd history. The caller can supply a serializable program. Network transport and distributed process groups are outside this runtime.
- Use `@op` for synchronous device code. Both threads share a CUDA stream. An op returns device tensors as soon as work launches. Use `await host(tensor)` for a CPU value. Keep training forwards, gradients and optimizer updates local.
- `@op.batch(limit="micro_batch_size")` turns a method taking `(mode, list[Item])` into an awaitable taking `(mode, item)`. Each actor, method and mode has a FIFO. A full batch runs immediately. A partial batch becomes eligible after `batch_wait_seconds` (default 1 ms) from first consideration by the device thread. The method can split by shape and must restore request order.
- Without `initial`, every actor wakes in its default use. For explicit phases, declare e.g. `"initial": "fit", "placements": {"fit": {"policy": "train"}, "draw": {"policy": "sample"}, "idle": {}}`. Join outstanding actor calls and finish gradient updates before `await switch("draw")`. A sampling policy parks optimizer state on CPU. Omitted actors sleep. The application owns synchronization and any tensors it retains across switches.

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

FLUX.1 consumes packed `[1, tokens, 64]` latents, pixel `image_size`, `prompt_embeds` and `pooled_prompt_embeds`. Enable `transform.save_negative` when using negative CFG or SFT conditioning dropout. `DiT.sample` projects the row once for the whole trajectory. A prediction that reads another input declares it in `extra_inputs`. `start(velocity)` creates an async callable for each trajectory or branch, keeping momentum history local to that call.

## Extension points

| Registration | Responsibility |
|---|---|
| `actor_registry`, `entry_registry` | Resource lifecycle on `Actor` and application control in `Entry.main` |
| `data_registry` | `BaseData.open` yields a sized `Reader` with async indexed access |
| `task_registry`, `preset_registry` | `BaseTask` selects fields and `BasePreset` implements model-family encodings |
| `sampler_registry`, `transition_registry`, `prediction_registry` | Compose trajectory, step and velocity programs with the same async callable interface |

A new DiT actor implements `load`, `condition_keys` and `forward_batch`. Use `ModelLoader` for construction and `setup_learning` to select trainable parameters. The runtime has no knowledge of row keys, sampler stages or training steps.
