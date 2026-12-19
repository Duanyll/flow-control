# Runtime

`flow_control/fc2/runtime` runs an asyncio loop beside a device thread on each rank of a job and puts the work that several ranks must do in the same sequence into one order, so that code above it is ordinary coroutines and code on the device thread is ordinary synchronous SPMD code. Its concepts are the **actor** (owner of resources that outlive a call), the **device method** (`@op`, a synchronous actor method on the device thread), the **exported coroutine** (`@rpc`, callable from another rank), the **collective call** (one that every participating rank makes), the **placement** (which actors are awake on which ranks, and for which use) and the **hub** (the rank that orders shared work).

The [guide](guide.md) walks through training and inference jobs. [Design decisions](decisions.md) records the reasons behind state ownership, RPC and checkpoints.

## Configure a job

Launch one process per rank with `torchrun`. A single process needs none of the fields below. On each node, GPUs go to ranks in local rank order, skipping `cpu_ranks`.

### Train one sharded model on every rank

```jsonc
{
  "sharded": ["policy"]  // one shard group over all ranks
  // "device": "auto",                   // cuda when available
  // "batch_wait_seconds": 0.001,        // how long a partial batch waits for more callers
  // "collective_timeout_seconds": null  // end the job when a collective call has waited this long
}
```

### Run replicas of a sharded model

```jsonc
{
  "meshes": {"policy": {"ranks": [0, 1, 2, 3], "shard": 2}}  // replicas (0, 1) and (2, 3)
}
```

An actor in neither `sharded` nor `meshes` is an independent copy on each rank that hosts it.

### Drive GPU workers from one CPU entry

```jsonc
{
  "cpu_ranks": [0],
  "entry_ranks": [0],  // default: every rank runs the entry
  "meshes": {"policy": {"ranks": [1, 2], "shard": 2}}
}
```

### Change what is resident between phases

```jsonc
{
  "initial": "fit",  // default: "default", which wakes every actor as "default"
  "placements": {
    "fit": {"policy": "train"},  // a use on every rank that can host the actor
    "draw": {"policy": "sample", "vae": {"ranks": [1]}}  // omitted actors sleep
  }
}
```

### Keep some replicas awake

```jsonc
{
  "placements": {"serve": {"policy": {"use": "sample", "ranks": [2, 3]}}}  // whole replicas only
}
```

The first placement that wakes a meshed actor names its full mesh. A subset there ends the job in `Runtime._apply`.

## Who waits on whom

Within a rank, a coroutine hands work to the device thread and gets device tensors back as soon as the method returns.

```mermaid
sequenceDiagram
    participant C as coroutine on the loop thread
    participant Q as DeviceQueue
    participant D as device thread
    C->>Q: await actor.encode(mode, item)
    Q->>D: up to limit items of one mode
    D-->>C: device tensors at launch
    C->>C: tensor math, await host(t)
```

Across ranks, the hub turns requests into one sequence of posts. A rank acts on a post before it reads the next one.

```mermaid
sequenceDiagram
    participant A as rank 1
    participant H as rank 0, Control on the hub
    participant B as rank 2
    A->>H: Control.gather or Control.submit
    B->>H: Control.gather
    H->>A: Control._result or Control._launch
    H->>B: the same post, in the same step
    A->>A: enqueue the device operation
    B->>B: enqueue the device operation
```

## Python spec

```python
@actor_registry.register("toy")
class Toy(Actor):                             # frozen config; state in PrivateAttr
    type: Literal["toy"] = "toy"
    micro_batch_size: int = 4

    def load(self) -> None: ...               # device thread, once, before the first wake
    def wake(self, use: str) -> None: ...     # also called to change use while awake
    def sleep(self) -> None: ...
    def close(self) -> None: ...              # also after a failed load

    @op                                       # this rank, in submission order
    def reset(self) -> None: ...

    @op.batch(limit="micro_batch_size")       # one FIFO per actor, method and mode
    def encode(self, mode: str, items: list[Tensor]) -> list[Tensor]: ...

    @op.batch(limit="micro_batch_size", sharded=True,
              use=lambda mode: "train" if mode[1] else None)
    def forward(self, mode: tuple[str, bool], rows: list[Row]) -> list[Tensor]:
        count = max(self.shard_gather(len(rows)))  # one host value from every shard member
        ...                                   # shard collectives; rows is [] on a member with no caller

    @op.spmd(use="train")                     # every rank of the mesh calls it
    def step(self) -> None: ...               # mesh collectives

    @rpc                                      # runs where the actor is awake
    async def sample(self, row: Row) -> Tensor:
        return await self.forward(("default", False), row)


@entry_registry.register("demo")
class Demo(Entry):
    type: Literal["demo"] = "demo"
    toy: ActorName[Toy]                       # the config stores the actor's name

    async def main(self) -> float:
        rt, toy = current(), self.toy.get()   # the runtime's own instance for that name
        image = await toy.sample(row)         # routed by placement; values in and out
        async with asyncio.timeout(5):        # cancels the handler on rank 1 as well
            other = await rt.invoke_on(1, "toy", "sample", row)
        loss = (await toy.forward(("default", True), row)).mean()  # the graph stays on this rank
        await toy.step()                      # collective: every rank of toy's mesh makes this call
        mean = await rt.world.entries.mean(float(await host(loss)))
        async with rt.placement("draw"):      # every rank has switched, here and on leaving
            ...
        return mean
```

| Call | Takes part | Order | When its caller is cancelled |
|---|---|---|---|
| `@op`, `@op.batch` | this rank | submission order within a queue | removed if the device has not taken it |
| `@op.batch(sharded=True)` | the caller's shard group | hub | the caller leaves; its row stays in the batch |
| `@rpc`, `invoke`, `invoke_on`, `broadcast` | one rank per call | none between calls | the handler is cancelled; the caller returns after its reply |
| `@op.spmd` | every rank of the mesh | hub | delivered after the round has formed; the method still runs on every rank |
| `switch`, `placement` | every entry calls; every rank applies | hub | delivered after the decision; the change still completes |
| `world.entries.gather`, `mean`, `broadcast`, `barrier` | every entry | call order | delivered after the round has formed |

A full batch runs at once. `DeviceQueue._next` holds a partial local batch for `batch_wait_seconds` from when the device thread first considers it, and later operations can overtake it meanwhile. `Control.submit` announces a partial sharded batch `batch_wait_seconds` after its first caller, and the batch launches earlier when another member's launch arrives. A sharded batch method is found by name on the actor's class. Its mode travels between ranks, so the mode consists of JSON scalars and tuples of them.

## Extension points

| Registry | A new member implements | It may use |
|---|---|---|
| `actor_registry`, base `Actor` | the lifecycle hooks, device methods and exported coroutines | `self.device`, `self.shard_gather`, `self.mesh` and `self.mesh_group` (`None` without a mesh), `self.shard_group` (`None` unless the shard has several ranks) |
| `entry_registry`, base `Entry` | `main`, and `validate_actors` for checks before anything loads | every call in the table above |

Members live beside the subsystem they serve under `flow_control/fc2/`, or in `flow_control/contrib/` and `local/` loaded through `imports`. The runtime knows nothing about row keys, samplers, steps or policy versions.

## Core contracts

### 1. An actor's resources are reached through its device methods

An actor owns its resources: weights, optimizer state and anything else that outlives a call. Its device methods and lifecycle hooks are the only code that uses them, and they run one at a time on the rank's device thread. A resource is therefore never used in two places at once, and no other thread writes it. The rule is about ownership. It covers any state an actor keeps for its device methods, of which modules and optimizers are the usual case. State an actor keeps for its coroutines, such as a client session, stays on the loop thread in the same way.

What a device method returns belongs to the coroutine that called it. The coroutine computes with its tensors on the loop thread. Both threads launch on one CUDA stream, so a returned tensor is valid in any later operation. `await host(t)` reads a value without stopping the loop. `.item()` and `.cpu()` on the loop are correct but stall every coroutine of the rank, and on the hub the ordering for every rank.

Grad mode, context variables and other per-thread state do not follow a call to the device thread. A device method takes them as arguments: `DiT._velocity` receives `grad` in its mode.

A rank with no GPU that hosts no actor has only the loop.

### 2. A device method is plain SPMD code

Inside a device method, write collectives as in any SPMD program. `@op.spmd` methods may use the groups of the actor's mesh. Sharded batch methods may use the shard group and `shard_gather`. The runtime makes every participant enter the method once, at the same place among the operations they share. A local method has no peers and issues no collectives. A `sharded=True` method takes the local path when the shard is one rank, and both kinds do for an actor without a mesh, on each rank separately.

A device method cannot await. An exception that leaves it ends the job, because a peer may already be inside the matching collective. Returning the wrong number of batch results does the same. Validate before calling.

`Runtime.require` refuses a call before the method runs, with a `RuntimeError` the caller can handle, when the actor is asleep on this rank, awake for another use than the method declares, or, for an SPMD method, not awake on its full mesh. An actor awake as `default` serves every use. The check runs when the call is made and again when it reaches the device, so a batch still waiting when its actor goes to sleep is refused too.

### 3. One order for shared work

Any two ranks enqueue the device operations they share in the same relative order. This covers sharded launches, SPMD calls and placement changes, for any combination of overlapping meshes.

`Control` on the hub, `world.ranks[0]`, writes each outcome to all its recipients in one synchronous step. `Control._result`, `Control._launch` and, for a switch, `Runtime._decided` enqueue before they await anything. Keep both properties when changing `control.py` or `peers.py`.

The hub and the links between ranks are private TCP. Process groups carry only model collectives and the seed and checkpoint files.

### 4. Collective calls belong to the entry program

`switch`, `world.entries.*` and `@op.spmd` methods are collective. Every entry calls `switch` and the entry exchanges. Every rank of an actor's mesh calls its SPMD methods from its entry, and entries outside the mesh do not. `@op.spmd` raises when the mesh includes a rank that runs no entry.

The hub pairs the oldest waiting call of each rank: placement decisions together, entry exchanges together, SPMD calls per actor. It compares what was called, which is the method, the decision or the `gather` tag, and not the arguments. An entry therefore makes the calls of one kind from one task. Calls of different kinds can be in flight together.

Ranks that make different calls all get a `RuntimeError` naming each rank's call. A rank that never makes the call leaves the others waiting. With `collective_timeout_seconds` set, a rank that has waited that long for the others' call ends the job as in contract 7. The timeout is not an exception, because a caller that caught it would have left the round. It does not bound the time ranks take to apply a placement.

A collective call cannot be taken back. A cancelled caller is released once its round has formed, and the operation still runs on every rank. An exported coroutine serving another rank cannot make one, since it could be cancelled before it joins, and `Control.gather` raises there.

### 5. Calls between ranks carry values

An exported coroutine receives and returns JSON scalars, lists, tuples, `Row`s and mappings with string keys, and tensors that do not require grad. `world.entries.gather` takes the same values, already on the host. The grad rule is checked on every call. The other types are checked only when a value crosses ranks, where anything else raises `TypeError`.

`@rpc(inputs=...)` selects the inputs on the sender. `@rpc(on=...)` on a `Config` sends the program as JSON and rebuilds it on the receiver, which must already have imported its class as a built-in or through `imports`.

`Runtime.destination` sends a call to the caller's rank when the actor is awake there, otherwise to the placement's ranks in rotation. Independent calls have no order. Nothing retries, and a failed call does not undo what it changed.

An error on the caller's rank raises as it is. An error on another rank raises `RuntimeError` with the original type and message in its text.

Cancelling the caller cancels the handler, which stops at its next await. The caller returns after the other rank has replied. Device work the handler already launched still runs.

### 6. A placement change applies everywhere before `switch` returns

Every entry calls `switch(name)`. It returns when every rank, including workers, has applied the change. The lifecycle hooks run on each device thread at the same place among shared operations.

A coroutine that is in flight continues across a switch. Each of its later calls is checked against the placement in effect when that call reaches the device.

`placement(name)` switches on entry and back on a normal exit. If its body raises, the placement stays and the exception propagates. `placement(None)` keeps the current placement, for a phase that has none configured. The placement named `default` wakes every actor as `default` unless `placements` defines it.

### 7. A failure ends the job

An exception that leaves a device method, a lifecycle hook or `Entry.main` ends the run. In a single process `Runtime.run()` raises it after cancelling child tasks and closing actors. In a multi-rank job `World.abort_distributed` writes the traceback to stderr and exits with status 1 without cleanup. The hub sees any rank leave and every rank sees the hub leave, so the others exit with `Rank N left before the job agreed to exit`. Recovery is a restart from a checkpoint.

### 8. Exit completes shared work

When every entry has returned, `Runtime._leave` on each rank finishes the requests it is serving, runs the shared device operations already ordered and then stops. An operation whose caller left early still runs on every rank.
