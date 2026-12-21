# Runtime telemetry

Add `"telemetry": {}` beside `actors` and `entry` for counts and batch sizes. Omit it to disable collection. For host timings and named spans, add `timing`.

```json
{
  "telemetry": {
    "output_dir": "runs/telemetry",
    "window_seconds": 15,
    "timing": {"detail_sample_rate": 0.01}
  }
}
```

Each rank, including a worker without an entry, appends windows to `output_dir/rank<N>.jsonl`. Use a fresh directory per run. The loop and device thread exchange their own counters with a background writer. A slow writer extends a window. A sleeping device thread hands over its window when it wakes. Read `duration_s`, `end_unix_s`, `thread` and `device_age_s` before aligning windows with external GPU monitoring. Shutdown flushes both threads.

## Reading a window

Each item in `metrics` has a `kind`, labels, `counts` and `histograms`. Missing counters are zero. Histograms store exact `total` and `count`. Each bucket records the frequency at its integer upper bound, exact through 64 and rounded up to powers of two above that. Times are in microseconds. Sum counts and bucket frequencies across windows before computing ratios or quantiles.

| Kind | What it measures |
|---|---|
| `batch` | Local queue. The loop counts published and cancelled requests. The device records rows taken, full or timed-out batches and rows skipped after take. |
| `sharded` | Rows contributed by this rank when the shared batch launches. Empty participations are separate. A partial batch may be launched by a peer. |
| `op` | Device method invocations and actual input sizes for batch operations, after local cancellations. |
| `forward` | Dense DiT model calls by actor, variant and grad mode. Compare `rows` to `group_rows` for repeated inputs. `padding` counts synthetic and shard-alignment inputs. A real example repeated by SFT to keep a replica participating still counts as a model input. |
| `device` | Time the device thread spent waiting with no queued work (`idle_us`) or waiting to fill a batch (`batch_wait_us`). |
| `span` | Caller elapsed time for named work, including `prepare`, `sample`, `decode`, `score`, `judge`, `rollout_wait`, `update`, `http`, `queue` and `encode`. |
| `rpc`, `local_rpc`, `control`, `host` | Call outcomes and sampled caller waits. |

For one queue, divide `counts.full` by `histograms.rows.count` for its full-batch fraction. Divide `histograms.rows.total` by `limit * histograms.rows.count` for occupancy. A full queue of four can turn into physical forwards of two, one and one when layouts differ. Even consistently full physical batches can have idle gaps between them.

Timing captures every named span and the first row's wait per batch. `detail_sample_rate` controls individual row waits and fine-grained RPC and host timings. For a custom program use a fixed name such as `with span("rerank"):` around the await, importing `span` from `flow_control.fc2.runtime`. Keep request IDs and user inputs out of labels.

Concurrent and nested spans overlap. Device method elapsed time covers host submission. GPU execution can continue after it returns. Use the separate `profile` sink for detailed Kineto traces of a training step. Regular telemetry adds no device synchronization or distributed collection.
