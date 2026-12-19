# Porting FC1 implementations to FC2

The inventories cover FC1's built-in modules. Existing experiments under `flow_control/contrib/` are out of scope. Destinations under `flow_control/fc2/` show how to group related implementations as each family grows. The existing [rollout implementation](../rollouts.md) is an example.

| Area | Inventory | First useful check |
| --- | --- | --- |
| Model architectures, variants, tasks and presets | [Models and processors](models.md) | Compare fixed inputs on one device and a shard, including different sequence lengths. |
| Samplers, scoring, programs and objectives | [Algorithms](algorithms.md) | Compare seeded trajectories and losses with FC1. Exercise both local replay and delegated endpoint sampling. |
| Data, inference, serving, observability and deployment | [Platform](platform.md) | Feed the same request through online, cached and batch paths. Check committed progress after restart. |

## Dependency direction

An arrow means the module on the left imports the module on the right. The same direction applies to annotations.

```text
training/entries   → training/dynamics, training/plan, rollouts, data, processors
training/dynamics  → training/objectives, training/update, models, samplers
training/validation, serving, inference/batch → inference/generation
inference/generation → processors, models/sampling, rewards
rollouts/programs  → rollouts/base, rollouts/pairwise, processors, rewards
rollouts/base      → rollouts/advantage, samplers, processors/base
rewards            → llm, runtime
models/sampling    → models/dit, samplers
processors/tasks   → processors/base
processors/presets → processors/base, processors/encoders
models, processors/encoders, samplers, data/readers, llm → runtime
```

Keep a family's abstract types, callable protocols and registry in the family. Put concrete implementations in child modules. A child imports its contract directly. The application loads implementations in dependency order in `register_builtins()` and rebuilds the schema after plugins load. Avoid importing a package facade from its own children. The existing type-only edge from `runtime/actors.py` back to `Runtime` has a possible extraction in [Platform](platform.md#imports).

Pass capabilities into algorithms at the call site. The sampler accepts `Velocity`. A rollout program accepts `SampleOne`. Neither callable has to be serialized. RPC boundaries use named actors and registered config methods. Training owns the ordered collectives for ranking and updating. Concrete experiments can stay in plugin modules.

## Runtime boundaries

The current primitives cover the ordinary ports listed above. A few deployment choices need separate work.

- A second source of sharded forwards on training ranks needs an ordering protocol with SPMD backward and optimizer collectives. Today use separate phases or disjoint ranks for those collectives.
- Model replacement across live replicas needs a coordinated switch. Changing mesh membership or the actor graph currently requires restarting the deployment.
- GRPO replay stays on the sampling rank. Delegating trajectories with remote lifetimes or broadcasting updates for a fully asynchronous learner would require additional design.

Keep placement and variant names as they are while porting. A component can use an actor binding, a named use or a variant alias without changing the runtime's dependency model.
