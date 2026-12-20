# FC2 design decisions

These are design constraints and tradeoffs. See [the runtime](runtime.md) for the implemented surface and its contracts.

## State has an owner

A frozen Config describes behavior and can be rebuilt on another process. An Actor owns long-lived resources, including model weights, gradients, optimizers and queues. Each coroutine owns its working state. A sampler can keep history in a closure. A scheme can keep a pipeline of pending scores in local variables. Neither requires a new runtime abstraction. Treat mutable members of a frozen configuration as read-only too.

Entry code chooses how to schedule work. Algorithms decide which data and policy versions they can consume. The runtime routes calls, runs device operations and changes residency at explicit boundaries. It has no notion of an epoch, a trajectory, a policy version or a prompt group.

## Process membership and communication

A GPU job has a fixed set of ranks, one per GPU. Any nonempty subset can run the entry. Every rank owns a device queue. In a multi-rank GPU job, the default NCCL group spans all ranks. An actor mesh is fixed for its lifetime. Placement can activate a subset of complete replicas. Changing a shard boundary would require moving weights and training state. A placement change alone cannot do that.

Every shard member enters the selected device op exactly once, including passive members with empty inputs. The model aligns its internal forwards within the shard. With shard size one this coordination disappears. Replicas can run independently during inference. Replicated training still needs gradient synchronization.

Declare which ranks must launch a device method. A sharded batch can originate on one rank. An SPMD method needs a call from every mesh member. Both share a launch order where they intersect. The runtime coordinates CPU submission while earlier GPU work can continue. The model still owns its collectives and the application chooses when it needs a result on the host.

Treat placement as a world operation. Agree on the requested change and order it with device launches. Every entry resumes once all ranks have applied it. An in-flight coroutine can continue across the switch and its next op must find an active actor. Entries join any work that requires the old placement.

An RPC target identifies one actor. The coroutine body can use other actors later, just as a local coroutine can. Only the application knows when those dependencies end. There is no implicit RPC drain at a switch.

The runtime checks residency. Actors interpret the use passed to `wake` and can check `self.use` inside a device method. Letting a per-rank callback reject a shared launch could make two ranks skip different launches and silently combine unrelated reductions. Once the method starts, an unhandled exception is fatal. Any recovery inside an op must preserve the collective sequence and the actor's state. The distributed failure path reports the traceback and exits immediately so the launcher can stop the job.

Keep independent collective sequences separate. Entry decisions, model collectives and background checkpoint writes can progress at different rates. An entry waiting at a rendezvous must leave its loop and device able to serve peers. Telemetry should be sent independently of training collectives.

For variable training graphs the default is to finalize gradient reduction after backward. This trades communication overlap and possibly extra gradient memory for flexibility. For regular graphs, a user may assert a fixed count of differentiable forwards per backward and opt into overlapped reduction. Check the count locally, including padding and excluding recomputation. The caller still owes compatible parameter participation and reduction order. Measure full training separately from LoRA.

## RPC is a call with a value boundary

Only exported methods run remotely. Send a registered name, configuration and selected inputs. Keep autograd graphs local. A single call can run a whole sampling loop or enqueue an item on a stateful actor. The actor owns synchronization across awaits. Independent callers have no global ordering guarantee. A failed reply does not prove the operation had no effect. Avoid transparent retries of mutations.

Local and remote RPC handlers follow the same ban on entry collectives. Even if cancellation were disabled, two requests sent to several ranks could arrive in opposite orders. If both handlers called the same collective, the hub could pair contributions from different requests. For work such as synchronizing weights across placements, the entries can agree on a single `@op.world` call. The hub sends it to every rank, including ranks that run no entry.

Prefer copies with clear ownership. The sender keeps the source valid through transmission. The recipient owns the result. Measure transmitted bytes before optimizing. For a large decoded image, first consider encoding or saving it beside the VAE. A future direct transfer into a destination buffer should make readiness and source reuse explicit. Distributed object references and global zero-copy are outside the initial design.

## Checkpoints and reproducibility

Actors expose restorable state and own the model-specific DCP conversion. Checkpoint storage owns staging, publication and recovery of a committed snapshot. Entry code chooses the progress it can meaningfully restore. Do not serialize live coroutines or wait for all work in the application to stop just to take a snapshot.

- Steps can reconstruct a deterministic index order from a committed update.
- Bulk can restart at a completed batch boundary.
- Lookahead may discard speculative results and refill from the committed cursor. Recomputed samples may use newer weights.
- A future asynchronous producer and trainer may restore only persistent trainer state. Arrival order can vary even when starting from the same seed.

The snapshot must pair consistent actor state and progress in every scheme. A scheme also defines when a sampling call may observe a newer version of the weights. A broadcast notification alone cannot make a weight update atomic.
