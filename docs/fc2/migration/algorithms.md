# Sampling, rewards and training

Paths below are proposed destinations under `flow_control/fc2/`. The tables distinguish working algorithms from the work needed to cover FC1. Move each implementation when extending its family.

## Sampling

Keep `Program`, the `Velocity` protocol and the prediction, transition and sampler registries in `samplers/base.py`. Give each trajectory and each independent prediction branch its own closure. The existing device queue can batch their model calls.

| Destination | Available | Work to port from FC1 |
| --- | --- | --- |
| `samplers/predictions/{model,cfg,momentum,tiled}.py` | Model, CFG including asymmetric variants, contrib momentum | CFG renormalization, CFG++, tiled predictions with feathered stitching |
| `samplers/transitions/{base,euler,ddim,cps,dance,flash,differential}.py` | Euler and stochastic Euler | DDIM, CPS with its own likelihood, Dance, Flash with clipped noise, differential diffusion with a reference and mask |
| `samplers/trajectories/{grid,window,sequential}.py` | Full grid | Partial and explicit grids, random SDE windows, sequential stages, renoise, initialization from a condition image |
| `samplers/trajectories/{dpm,sa,unipc}.py` | | DPM, SA and Flow-UniPC multistep methods |
| `samplers/shift.py` | Constant, linear, squared, FLUX.2 and logit-normal schedules | Inverse curves for grids starting or ending inside the schedule |

Give the transition the grid index and length in the step row. It can pass the coefficients for CFG++ to its prediction. This removes the FC1 imports from prediction back to transition and from transition back to trajectory. For sequential stages, carry the final sigma alongside the latent and include every child's external inputs in the RPC projection.

## Rewards and rollouts

Keep scorer and judge contracts in `rewards/base.py`. A scorer can use prompt text, references or metadata. An actor owns any tokenizer, model or ONNX session. A group coroutine can call many scorers and judges, sharing the same decoded images locally.

| Destination | Available | Work to port from FC1 |
| --- | --- | --- |
| `llm/{client,server,messages}.py` | HTTP chat completions and managed vLLM | Multiple endpoints, bounded backoff on 429/503, model discovery and image resizing/compositing |
| `rewards/scorers/{brightness,vision,rational_rewards,unified_reward}.py` | Brightness, vision scoring and pairwise vision judging | Rational Rewards for generation and edits, UnifiedReward scorer and judge, response parsing and format retries |
| `rewards/scorers/{aesthetic,clip_score,clip_image_similarity,hpsv2,image_reward,pickscore,iqa,ocr}.py` | | Local model scorers and CPU preprocessing, one file per implementation |
| `rewards/scorers/geneval/{actor,evaluate}.py` | | Detection and crop classification in the actor, metadata checks and object relations in the evaluator |
| `rewards/normalize.py` | | Per-component identity, affine, sigmoid and clamp transforms before advantage estimation |

Use `rollouts/programs/{pointwise,round_robin}.py` for group construction and scoring. Pair selection and order swapping belong in `rollouts/pairwise.py`. Keep the sampling callable's protocol in `rollouts/base.py` so that programs can invoke it without importing a training entry or dynamics class.

The entry collects small reward columns and group identifiers at a consistent point across ranks. The program chooses the estimator in `rollouts/advantage.py`. Compare FC1 per-prompt centering with global or group standard deviation, global normalization and GDPO separately. Preserve the loss denominator when migrating zero-weight rows. An advantage of zero still leaves the NFT reconstruction term active.

An optional adapter for legacy reward servers can live in `rewards/scorers/remote.py`. New model scorers can use the same actor RPC as other models. Experiment-specific anchors, projection and gating can remain in contrib programs.

## Training

| Destination | Available | Work to port from FC1 |
| --- | --- | --- |
| `training/entries/{steps,bulk,lookahead}.py` | Steps, bulk placement changes and one batch of lookahead | Configurable lookahead depth and prompt selection |
| `training/{plan,update}.py` | Global loss scaling, microbatches and empty participants | Shuffle and expand actual training items per inner epoch. Separate optimizer batch size, rollout batch size and epoch EMA cadence |
| `training/dynamics/{sft,endpoint,grpo}.py` | SFT, NFT and local Euler GRPO | Share endpoint re-noising and auxiliary predictions. Replay the actual stochastic transition for each recorded step |
| `training/objectives/{base,nft,ram,awm,weighted_fm,sifr}.py` | NFT inside dynamics | Extract endpoint loss, variant requirements and detached metrics. Add RAM, AWM, weighted flow matching and SIFR |
| `training/weighting/{timestep,loss,draw}.py` | Logit-normal draws, uniform, sigma-squared and CosMap loss weights | Uniform, mode, power-law, shifted uniform, shifted and plateau logit-normal draws. Random or stratified grid draws, windows and continuous draws |
| `training/{validation,checkpoint}.py` | Fixed previews in Steps and committed progress with model state | Reuse `inference/generation.py` for initial and periodic multi-variant rollout validation with optional scoring and annotations. Include additional named state in checkpoints |

For endpoint training on grid timesteps, return the executed sigma sequence with the endpoint. GRPO keeps replay tensors local to the training rank. For SIFR, place the schedule and dual price rule in `training/objectives/price.py`. Run the drift probe at the epoch boundary and save controller state with the committed update. Keep mutable price history outside frozen configuration.

## Imports and distributed execution

- Entries compose programs and dynamics. Dynamics use models, samplers and loss functions. Programs use samplers and rewards. Rewards can use the LLM client. The model binding in `models/sampling.py` supplies the velocity callable to a sampler.
- Import protocols and result types from their defining modules, including in annotations. Load concrete implementations through `register_builtins()` before rebuilding the runtime schema. Keep package exports separate from registration dependencies.
- The existing RPC, batched ops and entry collectives cover the algorithm ports above. Lookahead can overlap independent scoring. A background call that reads the training policy across several awaits can observe different versions during one sample.
- **Shared devices need ordered collectives.** Before overlapping sharded inference with training on intersecting ranks, verify that every rank orders inference launches and SPMD backward and optimizer collectives consistently. A local FIFO alone cannot establish this order. Use disjoint placements or sequence these phases until a shared ordering mechanism is verified.
