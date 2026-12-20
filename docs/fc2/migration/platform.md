# Data, execution and run management

Paths below are relative to `flow_control/fc2/` unless specified. The [runtime](../runtime.md) already covers indexed data access from concurrent coroutines, model placement and SPMD entries. Most remaining work concerns how an application prepares rows, publishes artifacts and owns its progress.

## Data and preprocessing

`data/readers.py` has the async `Reader` and the source registry. `data/sources/` holds inline rows, captioned images and the cache source. `data/cache/reader.py` reads directory, LMDB and packed tar caches and `data/cache/writer.py` writes directories. `entries/preprocess.py` has one writer, bounded concurrent preparation and atomic publication of `meta.json`.

| FC1 behavior | Proposed home | Work at the boundary |
|---|---|---|
| [Sources](../../data/data.md#sources) | `data/readers.py` for contracts, `data/sources/{inline,plain_directory,cache}.py` for existing sources | Add `csv.py`, `jsonl.py`, `lines.py`, `parquet.py`, `huggingface.py`, `raw_directory.py`. Implement limit and concatenation in `data/sources/compose.py`. Preserve stable keys and distinguish raw and prepared rows. |
| Attachments and JSON fields | `data/attachments.py` | Decode selected paths, lists and arrays in worker threads. Let the task select fields. Preserve unknown fields in `Row`. |
| [Cache formats](../../data/formats.md) | `data/cache/{index,reader,writer,pack}.py` | Keep optional index metadata on `Reader` through `map`. FC2 currently retains only locations. Add LMDB writing and packing. Preserve keys, costs, shape signatures, image sizes and shard offsets without reading payloads for planning. |
| [Grouping](../../data/data.md#plans) and prompt selection | `data/plans/{plain,balanced,packed,prompts}.py` | Sort by cost within shuffled megabatches, support shard order and draw independent or chunked prompt batches. Return deterministic global row indices. Entries partition the indices and checkpoint the committed step or cursor. |
| Offline processing | `entries/preprocess.py` | Move the entry out of `data`. Add inference preparation, optional extra fields and key reassignment. Reuse the online processor methods. Keep stochastic resampling after cache reads and seed it by epoch and row key. |

Use `Reader.map`, `for_each` and `asyncio.to_thread` for the [preprocessing pipeline](../../scripts/cli.md#preprocess-pipeline). `@rpc` on encoder actors lets one entry distribute device work. Each output backend owns its write ordering and close semantics. An interrupted read or write can outlive its awaiting task.

## Generation and serving

`inference/batch.py` generates PNGs from raw or prepared inputs and shares `BatchGeneration` with `training/validation.py`. `inference/generation.py` turns one request into a decoded row and `inference/report.py` writes the previews. Extend them when adding scoring and [reports](../../data/formats.md#inference-report).

| Proposed home | Responsibility |
|---|---|
| `inference/generation.py` | Generate a decoded `Row` from one request. Reuse `processors/base.py` and `models/sampling.py`. Keep task outputs such as layers alongside `clean_image`. |
| `inference/batch.py`, `training/validation.py` | Partition by entry rank. Select variants, scorers and output destinations. Bind fixed comparison noise to the sample key. |
| `inference/report.py` | Write task previews, optional record caches and per-rank metrics. Merge complete files on the entry leader after writers finish. |
| `serving/entry.py`, `serving/request.py` | Run an HTTP entry on one rank. Validate per-request sampler and processor settings against the deployed actors. Keep the actor declarations fixed. |
| Optional `serving/gradio.py`, `serving/tasks/*.py` | Adapt the [FC1 UI](../../scripts/serving.md) for text, editing, control, inpainting and layers. Keep custom templates in the corresponding plugin. |

Changing a sampler uses a fresh configuration per request. Loading a checkpoint into an existing actor needs an actor operation and a request boundary that protects the update on every participating rank. Independent RPCs cannot make that update atomic. Replacing the actor graph or changing shard membership in place would require a new deployment primitive. Restart the job for these changes unless live replacement becomes a requirement.

## Run management and tools

| Existing support | Proposed addition |
|---|---|
| The CLI accepts patches and plugins, runs `flow-control fc2` under torchrun and emits a runtime schema. | Keep command parsing in `flow_control/scripts/`. An optional `fc2_launch.py` can choose process counts, apply environment settings and start torchrun before importing torch. Keep offline preprocessing a separate entry. |
| `models/parallelize.py` creates and verifies a DCP seed for a fixed mesh. | For multi-node use, supply storage visible to every mesh member. A node-local seed needs explicit staging on each node. Put offline export, conversion and fusion commands in `tools/{export,lora}.py`. Delegate weight naming and conversion to `models/export/lora.py`. |
| `training/checkpoint.py` saves a single learnable actor and progress to `.pt` or two alternating DCP slots through `checkpoints/{manifest,dcp,single}.py`. | Keep timing and resume policy in `training/checkpoint.py`. Add historical snapshots, retention or multiple actors to the storage modules. Store only progress the entry can reconstruct. |
| Rank logs and training loss | Add `observability/run.py` for run and attempt identities, `events.py` for metrics and artifacts, `collector.py` for TCP ingestion and JSONL append, `profile.py` for per-rank traces. Keep [reports and dashboards](../../training/outputs.md) optional consumers. |

Entry exchanges pair in call order through the [runtime](../runtime.md) hub. DCP uploads have their own Gloo group. Model collectives use the actor mesh. Send telemetry independently of those sequences. A single collector can aggregate events by run, attempt, rank and step without blocking training on a logging collective.

## Imports

`register_builtins()` imports concrete implementations before validation. Keep `__init__.py` exports narrow so importing a reader cannot register an entry or pull in a model. Load experiments through `imports`. Reuse independent `flow_control.utils` helpers for config, registration, logging and tensors.

- `entries/preprocess` imports data and processor contracts. A reader takes a callable from `Row` to an awaitable row. Data needs no processor or training annotation.
- Validation, serving and batch inference import generation. Reports consume rows and metrics. Generation and reporting have no dependency on a training entry.
- Checkpoint storage consumes state dictionaries, progress and a process group. Actor-specific conversions stay with the actor. Observability takes serializable events from callers.
- Keep application types out of `runtime`. To remove the `actors.py` type-only import of `Runtime`, extract `Config` into `runtime/config.py` and let `world.py` import only that base. Type the active context in `actors.py` against `World`, `DeviceQueue` and protocols for peer and shard calls. The concrete runner can then import all three implementations without a reverse import.
