# Models and processors

Source paths start at `flow_control/`. Destination paths start at `flow_control/fc2/`.
FC1 registers 24 [DiT tags](../../../flow_control/adapters/arch/), 23 [presets](../../../flow_control/processors/presets/) and six [tasks](../../../flow_control/processors/tasks/).
Each family can move independently once its required task and encoder interfaces are available.

## Shared model code

| FC1 source | FC2 destination | Present and remaining work |
|---|---|---|
| `adapters/{base,batching}.py` | `models/dit.py` | Keep `DiT` and `DenseDiT` here. Move the existing `Sampling` coroutine to `models/sampling.py`. |
| `utils/hf_model.py` | `models/loader.py`, `models/loading/{transformers,fp8}.py` | Fresh HF modules and diffusers meta construction work. Add Transformers skeletons, custom constructors and row-scaled FP8 dequantization where needed. Keep immutable files shared and live weights actor-owned. |
| `adapters/{variants,weights}.py` | `models/{variants,slots}.py`, `models/export/lora.py` | LoRA, extra modules, full weights, aliases and EMA exist. Add portable LoRA export and verify round trips through FC1 safetensors. |
| `adapters/parallelize.py` | `models/parallelize.py`, `models/blocks/{checkpoint,compile}.py` | Keep seed DCP and FSDP2. Add per-family block discovery, attention backend selection, selective checkpointing, dynamic dimensions and per-block compilation. Check variant selection during recomputation. |
| `training/mixins/base.py`, `utils/types.py` | `models/learning.py`, `models/optim/{optimizers,schedules}.py` | AdamW, exponential decay, clipping, optimizer parking and DCP exist. Add typed PyTorch and diffusers schedules, training metrics, and optional Prodigy or bitsandbytes optimizers on demand. |

Layerwise low-precision storage is optional. Keep its upcasting hooks separate from compiled blocks.
FC1's Accelerate device map spans GPUs in one process. Use actor placement and FSDP for supported families.
Preserving the exact device-map execution model would require separate process and device ownership.

## Architecture ports

Targets below are under `models/arch/`. Move current `models/flux1.py` and `models/ideogram4.py` when adding siblings.
Keep the model construction hook, condition keys, layout grouping and valid padding inputs with each architecture.

| Family | Destination | First integration check |
|---|---|---|
| FLUX.1 | `flux1/{base,fill,kontext,d_concat,n_concat}.py` | Base works. Check mask and reference packing, including expanded input projections on meta. |
| FLUX.2 | `flux2/{base,kv}.py` | Compare cached and uncached Klein reference attention. Include different reference counts. |
| FLUX.3, Krea2 | `flux3.py`, `krea2.py` | Check base and distilled or turbo time and guidance conventions. |
| Ideogram 4 | `ideogram4.py` | Existing actor supports asymmetric CFG. Complete the encoder and VAE path. Preserve rotary buffers across meta loading. |
| Qwen, Qwen 2.1 | `qwen/{base,edit,layered,v21}.py` | Exercise multimodal conditions, per-layer positions and variable layer counts. |
| LongCat, SD3, Z-Image | `longcat/{base,edit}.py`, `sd3.py`, `zimage.py` | Compare edit inputs and variable text lengths against single-row predictions. |
| HiDream O1 | `hidream/{base,modeling}.py` | Port custom modeling with full and dev weights. Check pixel scaling and fp32 time near the noise endpoint. |
| Cosmos3 | `cosmos3/{base,packing,kv}.py` | Run one packed sequence per forward. Check token positions, meta-safe rotary tables and cached text attention. |

## Tasks, presets and encoder actors

Keep `processors/base.py` for the task and preset interfaces and registries. Split the current FLUX.1 files as each package grows.

| FC1 source | FC2 destination | Work |
|---|---|---|
| `processors/tasks/`, `processors/tiles.py` | `processors/tasks/{t2i,tie,inpaint,t2i_control,tiled_t2i,qwen_layered}.py`, `processors/tiles.py` | T2I works. Add editing with multiple references first. Preserve mask, control, tile and layer fields in prepared rows. |
| `processors/presets/` | `processors/presets/<family>.py` | Mirror the FC1 family filenames. Keep release-specific defaults and resolution, cost and latent conventions together. Bind named encoders and VAEs. |
| `processors/components/encoder/` | `processors/encoders/{base,clip_t5,sd3,flux2,flux3,qwen3,qwen25vl,qwen21,krea2,cosmos3,hidream,ideogram4}.py` | T5 and CLIP exist. Let multimodal encoders accept images and return named fields including masks. |
| `processors/components/vae.py` | `processors/vaes/{base,flux1,flux2,qwen,ideogram4,identity}.py` | FLUX.1 exists. Factor Qwen 2.1 and Cosmos3 through the Qwen implementation. Keep posterior sampling choices explicit. |
| `processors/components/{llm,prompts}.py` | `processors/prompts/{enhance,templates}.py` | Use the existing LLM client actor for prompt enhancement. Keep templates with the owning task or family. |

Qwen Layered decodes a composite, a base image and separate layers. Provide a temporary decoded `Row` with `clean_image`, `base_image` and `layer_images` to consumers.
Keep the ordinary single-image path simple. Port the optional `contrib/efficient_layered/{adapter,processor}.py` together after the Qwen path works.
The optional `contrib/rgba_vae_training/{actors,loss,steps}.py` needs local generator and discriminator updates, both optimizer states in a checkpoint, and explicit FSDP wrapping of VAE submodules called outside `forward`.

## Runtime boundaries and imports

- Existing `@rpc`, `@op` and sharded batch ops cover these model calls. For FLUX.2 KV and Cosmos3 KV, allocate cache state inside each sampling call on the target process. Isolate branches, conditions and variants. Discard the cache with the trajectory and disable reuse for gradient calls or changing weights.
- Shard members receive the same op even with empty local inputs. Align physical forwards and retain padding graphs locally. A single device queue serializes individual updates. Overlapping independent forward collectives with backward on the same FSDP group would need shared ordering across ranks. Use separate actors on disjoint ranks or finish policy reads before training.
- Import `models/arch/* → models/dit → models/learning → models/variants → models/{slots,loader} → runtime`. Only `models/sampling.py` needs both DiT and the sampler interface. Samplers type their model dependency as a velocity callable.
- Import `processors/tasks/* → processors/base` and `processors/presets/* → processors/base` plus concrete encoder and VAE actor types. Encoders depend on the loader and runtime. Neither side needs a type import from training or inference.
- Keep package initializers light. Load concrete registration modules from `register_builtins()` before schema generation. Import optional model libraries inside construction methods.
