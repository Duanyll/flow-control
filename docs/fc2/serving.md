# Image serving

Run the [FLUX.1 example](../../examples/fc2/serve.jsonc) on a GPU with room for the resident DiT, text encoders and VAE.

```sh
uv run flow-control fc2 examples/fc2/serve.jsonc
```

The `serve` entry listens on `127.0.0.1:8000` by default. For multiple ranks use `"entry_ranks": [0]`. The other ranks serve the same actor calls as batch inference. Use a fixed placement. Each named recipe holds a `generation` and optional row `defaults`. The server admits up to `concurrency` active samples and `queue_size` additional samples across all routes. A request whose `n` exceeds the remaining capacity gets HTTP 429.

Use this server with trusted clients. There is no authentication. The native route accepts inline configurations using the deployment's registered components and named actors. Choose compatible processors, samplers and weights as you would for batch inference. An invalid combination can fail inside a device method and end the job.

## Playground

Open [the playground](http://127.0.0.1:8000/) on the serving host, or forward its port to your machine. The server includes the static page. No frontend build or separate process is needed.

- **Deployment** shows the public models, routing tables, actor names, limits and resolved recipes. Select a recipe to inspect all processor and sampler defaults.
- **Generate** and **Edit** build OpenAI Images requests from the deployed models and quality choices. Edit is available when a model has an edit or inpaint route. The [example](../../examples/fc2/serve.jsonc) only deploys text-to-image.
- **Native** loads an editable copy of a recipe into the request JSON. Select an image field and use **Add image** to insert a multipart reference. You can also write a request using a named `recipe` instead of `generation`. Loading a different recipe replaces the editor contents and attachments.
- Submit again while another request runs. **Recent requests** keeps active requests and up to 12 finished ones in the current tab until refresh. Select a row to inspect results, download individual PNGs or view the request and response metadata. **Resend** repeats the submitted body. Supply a seed to reuse the same noise. **Cancel** aborts the browser request. Device work already submitted may still finish.

The page reads `GET /v1/fc2/deployment` for the deployment snapshot and `GET /v1/fc2/schema` for the native request's Pydantic JSON Schema. Monaco loads on demand from jsDelivr. If the browser cannot reach the CDN, the JSON text area still supports formatting, attachments and submission. Requests and uploads go to the same origin as the page.

## Native generation

```sh
curl -sS http://127.0.0.1:8000/v1/fc2/generate -H 'Content-Type: application/json' \
  -d '{"recipe":"draft","seed":42,"row":{"prompt":"A green glass bowl","image_size":[512,768],"guidance":2.8}}'
```

Supply either `recipe` or an inline `generation`. For example, to change the sampling schedule while reusing the deployed actors, send this body to the same route.

```json
{
  "generation": {
    "processor": {"task": "t2i", "preset": "flux1"},
    "sampling": {"dit": "policy", "sampler": {"type": "grid", "steps": 16}}
  },
  "row": {"key": "bowl", "prompt": "A green glass bowl", "image_size": [512, 768]},
  "seed": 42,
  "n": 2
}
```

`seed` belongs at request level. The response contains `id`, the effective `seed` (random when omitted), and ordered `data`. Each item includes its `key`, `image_size` in height-width order, named base64 PNG outputs and any requested scores. By default the key is the string index starting at `"0"`. With an explicit key and several draws, the example returns `bowl:0` and `bowl:1`. To repeat a draw, use that final key with the same seed and `n: 1`. A changed physical batch size can still affect the result.

| Processor task | Typical row fields | Images returned |
|---|---|---|
| `t2i` | `prompt`, optional `image_size` | `clean_image` |
| `tie` | `prompt`, ordered `reference_images` | `clean_image` |
| `inpaint` | `prompt`, `inpaint_image`, `inpaint_mask` with white for repainting | `clean_image` |
| `t2i_control` | `prompt`, `control_image` | `clean_image` |
| `tiled_t2i` | `prompt`, `image_size`, optional row-major `tiles` with individual prompts | `clean_image` |
| `qwen_layered` | `clean_image`, `prompt`, optional `num_layers` | `clean_image`, `base_image`, `layer_images` |

Pass image bytes as base64 in JSON or upload a multipart form with a JSON field named `request` and refer to files by part name, e.g. `"reference_images": [{"part": "ref0"}]`. The adapter ignores unknown row keys. Server paths are unavailable.

On FLUX.1 and FLUX.2 weights with a guidance embedding, a row's `guidance` overrides the recipe's default, which overrides the actor's value. Zero is a valid override. Other weights ignore the field. Guidance can vary inside a batch and stays constant through CFG branches, tiles and replay. Configure classifier-free guidance separately on the prediction.

## OpenAI Images

The example deploys text-to-image generation. A public model maps each operation and quality to a recipe. Omitted quality selects `auto`. Define that key explicitly. Unconfigured qualities return HTTP 400.

```sh
curl -sS http://127.0.0.1:8000/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"model":"studio","quality":"low","size":"768x512","prompt":"A green glass bowl"}'
```

For edits, add a `tie` recipe using an editing model and map `models.studio.edits.auto` to its name. A separate `inpaint` recipe and `models.studio.inpaint.auto` mapping handle masked edits.

```sh
curl -sS http://127.0.0.1:8000/v1/images/edits \
  -F model=studio -F 'prompt=Render in watercolor' -F image=@source.png
```

For multiple references repeat `image[]`. With `mask`, send one source and a matching RGBA mask. Transparent pixels are repainted. Explicit sizes use width × height. Both routes support non-streaming responses with `created` and `data[].b64_json` containing PNGs. Streaming, file IDs and hosted URLs are unsupported.

Run `uv run -m flow_control.fc2.serving` for a CPU HTTP round trip with small test actors. See [telemetry](telemetry.md) to inspect queueing, sample times and physical batches.
