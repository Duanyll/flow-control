# Runtime

`flow_control/fc2/runtime` runs an asyncio loop beside a device thread on each rank of a job and puts the work that several ranks must do in the same sequence into one order, so that code above it is ordinary coroutines and code on the device thread is ordinary synchronous SPMD code. Its concepts are the **actor** (owner of resources that outlive a call), the **device method** (`@op`, a synchronous actor method on the device thread), the **exported coroutine** (`@rpc`, callable from another rank), the **collective call** (one that every participating rank makes), the **placement** (which actors are awake on which ranks, and for which use) and the **hub** (the rank that orders shared work).

The [guide](guide.md) walks through training and inference jobs. [Design decisions](decisions.md) records the reasons behind state ownership, RPC and checkpoints.

## Configure a job

Launch one process per GPU with `torchrun`. Each rank binds to `cuda:LOCAL_RANK` and keeps its own device queue for the whole run. `entry_ranks` selects which ranks also run `Entry.main`. The hub is always rank 0, even if it runs no entry.

In a multi-rank CUDA job, `World.open` creates the default NCCL process group over **all** ranks. A placement only changes actor residency. It leaves group membership intact, even on a rank with no awake actors. Each distinct mesh gets its shard and replica groups at startup, reusing `dist.group.WORLD` for an axis that spans the job. Seed files and DCP use separate Gloo groups. The hub orders work over TCP.

A single process needs no launcher and initializes no process group. For tests, `"device": "cpu"` runs the whole job on CPU with Gloo for multi-rank collectives. All ranks must use the same device type.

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

### Run an entry on just one of two GPUs

```jsonc
{
  "entry_ranks": [0],  // default: every rank runs the entry
  "sharded": ["policy"]  // both ranks own a shard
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

    @op.batch(limit="micro_batch_size", sharded=True)
    def forward(self, mode: tuple[str, bool], rows: list[Row]) -> list[Tensor]:
        if mode[1] and self.use == "sample":
            raise RuntimeError("A sampling placement cannot build a training graph")
        count = max(self.shard_gather(len(rows)))  # one host value from every shard member
        ...                                   # shard collectives; rows is [] on a member with no caller

    @op.spmd                                  # every rank of the mesh calls it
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
| `@rpc`, `invoke`, `invoke_on` | one rank per call | none between calls | the handler is cancelled; the caller returns after its reply |
| `@op.spmd` on a mesh | every rank of the mesh | hub | non-cancellable, waits for the device method to return |
| `@op.world` | every entry calls, every rank executes | hub | non-cancellable, waits for the function to return on every rank |
| `switch`, including the switches in `placement` | every entry calls, every rank applies | hub | non-cancellable, waits for every rank to apply the change |
| `world.entries.gather`, `mean`, `broadcast`, `barrier` | every entry | call order | non-cancellable, waits for the round's result |

A full batch runs at once. `DeviceQueue._next` holds a partial local batch for `batch_wait_seconds` from when the device thread first considers it, and later operations can overtake it meanwhile. `Control.submit` announces a partial sharded batch `batch_wait_seconds` after its first caller, and the batch launches earlier when another member's launch arrives. A sharded batch method is found by name on the actor's class. Its mode travels between ranks, so the mode consists of JSON scalars and tuples of them.

### Run a device function on every rank

Define a synchronous, module-level function and import its module on every rank, including workers. Every entry awaits the same call, for example `await sync_weights("policy", src=0)`. This example assumes every rank has an awake, **unsharded** copy with matching tensor shapes and dtypes and a synchronous `weight_tensors()` helper that returns them in a fixed order.

```python
import torch
import torch.distributed as dist

from flow_control.fc2.runtime import current, op

@op.world
def sync_weights(name: str, *, src: int) -> None:
    rt = current()
    actor = rt.actors[name]
    rt.require(actor)
    if rt.world.size > 1:
        with torch.no_grad():
            for tensor in actor.weight_tensors():
                dist.broadcast(tensor, src=src)
```

The function belongs to the job. It can call ordinary synchronous helpers on several local actors. Check residency with `rt.require(actor)` or `actor.use` before accessing their resources. The runtime does not wake actors or infer collective participants from the actors used inside the function. All ranks must issue matching collectives for each group they join.

Arguments are small shared values. Pass finite JSON scalars, lists, tuples, `Row`s and mappings with string keys. Pass actor names and look up tensors locally. The hub compares the full function name and a snapshot of the bound arguments including defaults. All ranks receive the same decoded values, with mapping keys sorted. Use lists or tuples when order matters. The function returns `None`. Completion means every device thread returned from the function. It does not synchronize CUDA. Establish stream dependencies before returning if the function starts asynchronous work on other streams.

## Extension points

| Registry | A new member implements | It may use |
|---|---|---|
| `actor_registry`, base `Actor` | the lifecycle hooks, device methods and exported coroutines | `self.device`, `self.use`, `self.shard_gather`, `self.mesh` and `self.mesh_group` (`None` without a mesh), `self.shard_group` (`None` unless the shard has several ranks) |
| `entry_registry`, base `Entry` | `main`, and `validate_actors` for checks before anything loads | every call in the table above |

Members live beside the subsystem they serve under `flow_control/fc2/`, or in `flow_control/contrib/` and `local/` loaded through `imports`. The runtime knows nothing about row keys, samplers, steps or policy versions.

## Core contracts

### 1. Actor resources stay on the device thread

An actor owns its resources: weights, optimizer state and anything else that outlives a call. Its device methods, lifecycle hooks and synchronous helpers called by world operations run one at a time on the rank's device thread. A resource is therefore never used in two places at once, and no other thread writes it. The rule is about ownership. It covers any state an actor keeps for its device methods, of which modules and optimizers are the usual case. State an actor keeps for its coroutines, such as a client session, stays on the loop thread in the same way.

What a device method returns belongs to the coroutine that called it. The coroutine computes with its tensors on the loop thread. Both threads launch on one CUDA stream, so a returned tensor is valid in any later operation. `await host(t)` reads a value without stopping the loop. `.item()` and `.cpu()` on the loop are correct but stall every coroutine of the rank, and on the hub the ordering for every rank.

Grad mode, context variables and other per-thread state do not follow a call to the device thread. A device method takes them as arguments: `DiT._velocity` receives `grad` in its mode.

### 2. A device method is plain SPMD code

Inside a device method, write collectives as in any SPMD program. A world function can use the default group even when only one rank runs the entry. `@op.spmd` methods may use the groups of the actor's mesh. Sharded batch methods may use the shard group and `shard_gather`. The runtime makes every participant enter the method once, at the same place among the operations they share. A local method has no peers and issues no collectives. A `sharded=True` method takes the local path when the shard is one rank, and both kinds do for an actor without a mesh, on each rank separately.

A device method cannot await. An exception that leaves it ends the job, because a peer may already be inside the matching collective. Returning the wrong number of batch results does the same. Validate before calling.

`Runtime.require` checks that the actor is awake on this rank when the call is made and again when it reaches the device. A local call or a batch still waiting when its actor goes to sleep raises a `RuntimeError` the caller can handle.

The actor decides what its use permits. `wake(use)` receives the new use during a switch. After the switch, `self.use` gives the applied use. An ordinary async method can reject a local request before submission. For example, `DiT.velocity` refuses a request for gradients while awake for sampling. The device method checks again before using its resources, including on shard members with no local rows. A placement may have changed while a batch was waiting.

An SPMD call on a mesh requires the full mesh to be awake. A failed residency check ends a distributed job. Never skip a collective based on a local check in a wrapper. Check inside the device method before the first collective and raise on failure, or coordinate a decision to skip on every participant. Finish SPMD calls before switching away from a placement they require.

### 3. One order for shared work

Any two ranks enqueue the device operations they share in the same relative order. This covers sharded launches, SPMD calls, world operations and placement changes, for any combination of overlapping meshes.

`Control` on the hub, `world.ranks[0]`, writes each outcome to all its recipients in one synchronous step. `Control._result`, `Control._launch` and `Runtime._decided` enqueue before they await anything. Keep both properties when changing `control.py` or `peers.py`.

The hub and the links between ranks are private TCP. Process groups carry device collectives and the seed and checkpoint files.

### 4. Collective calls belong to the entry program

**Collective calls are non-cancellable.** Every entry calls `@op.world` functions, `switch` and the `world.entries.*` exchanges. Every rank of an actor's mesh calls its `@op.spmd` methods from its entry, and entries outside the mesh do not. `@op.spmd` raises when the mesh includes a rank that runs no entry, even on a one-rank mesh. Without a mesh the method is local.

Await each collective to completion. Do not cancel its task or wrap it in `asyncio.timeout` or `wait_for`. If a task group cancels a caller during a collective, the runtime defers `CancelledError` until the call finishes as described in the table. Cancellation before the coroutine starts can still leave a rank missing from the round.

RPC handlers cannot call `@op.world` functions, `switch`, entry exchanges or SPMD methods on a mesh. This applies to local and remote calls, even with a single entry. A handler may submit a sharded batch because a single request suffices to launch it on every shard member.

The hub pairs the oldest waiting call of each rank on a channel. `@op.world`, `switch` and entry exit share one channel. Entries must agree on the entire decision, including world arguments or the placement name. Entry exchanges use a separate channel and match by operation and `gather` tag. Mesh SPMD calls match by method on a channel per actor. Exchange values and SPMD arguments can differ across ranks. Drive each channel from one task. Calls on different channels can be in flight together.

Ranks that make different calls all get a `RuntimeError` naming each rank's call. A rank that never makes the call leaves the others waiting. With `collective_timeout_seconds` set, a rank that has waited that long for the others' call ends the job as in contract 7. The timeout is not an exception, because a caller that caught it would have left the round. It does not bound the time ranks take to apply a placement or execute a world function. Failure to bind or encode world arguments ends a distributed job because it would leave a rank missing from the round.

User tags belong to `gather` alone. For example, `gather("mean", x)` and `mean(x)` in the same round raise on every entry. The hub identifies an SPMD method by its name on the declaring class. Define standalone SPMD functions at module scope with distinct qualified names.

### 5. Calls between ranks carry values

An exported coroutine receives and returns JSON scalars, lists, tuples, `Row`s and mappings with string keys, and tensors that do not require grad. The grad rule is checked on every call. Other types are checked when encoding a message between ranks.

`world.entries.gather` takes the same values, already on the host. It checks tensors even inside nested containers and on the hub itself. Use `await host(t)` to contribute a detached CPU value. A tensor that requires grad, a non-CPU tensor or a failure to encode a contribution ends a distributed job. Otherwise one rank could leave the round while its peers wait.

`@rpc(inputs=...)` selects the inputs on the sender. `@rpc(on=...)` on a `Config` sends the program as JSON and rebuilds it on the receiver, which must already have imported its class as a built-in or through `imports`.

`Runtime.destination` sends a call to the caller's rank when the actor is awake there, otherwise to the placement's ranks in rotation. Independent calls have no order. Nothing retries, and a failed call does not undo what it changed.

An error on the caller's rank raises as it is. An error on another rank raises `RuntimeError` with the original type and message in its text.

Cancelling the caller cancels the handler, which stops at its next await. The caller returns after the other rank has replied. Device work the handler already launched still runs.

### 6. A placement change applies everywhere before `switch` returns

Every entry calls `switch(name)`. An unknown placement ends a distributed job because rejecting a switch on one rank would leave a missing contribution. The call returns when every rank, including workers, has applied the change. The lifecycle hooks run on each device thread at the same place among shared operations.

A coroutine that is in flight continues across a switch. Each of its later calls is checked against the placement in effect when that call reaches the device.

`placement(name)` switches on entry and back on a normal exit. If its body raises, the placement stays and the exception propagates. `placement(None)` keeps the current placement, for a phase that has none configured. The placement named `default` wakes every actor as `default` unless `placements` defines it.

The switch back is itself a collective. If one entry catches an exception outside the context and continues, its next switch can pair with a peer's pending switch back. Handle recoverable failures inside the context and have every entry agree on how to proceed before leaving. Otherwise let the exception escape `Entry.main` and end the job.

### 7. A failure ends the job

An exception that leaves a device method, `load`, `wake`, `sleep` or `Entry.main` ends the run. In a single process `Runtime.run()` raises it after cancelling child tasks and closing actors. In a multi-rank job `World.abort_distributed` writes the traceback to stderr and exits with status 1 without cleanup. The hub sees any rank leave and every rank sees the hub leave, so the others exit with `Rank N left before the job agreed to exit`. Recovery is a restart from a checkpoint.

### 8. Exit completes shared work

Before returning, an entry joins any child tasks that can still submit work. When every entry has returned, `Runtime._leave` drains requests and pending batch proposals. All ranks first confirm that every proposal has been enqueued on its shard members. Each rank then waits for its shared device operations to run and for every rank to finish before stopping. This includes batches whose callers left early.

`Actor.close` runs only during final cleanup. After the ranks have agreed to exit, each rank closes its own actors independently. A `close` failure propagates on that rank and lets the other ranks finish their cleanup.
