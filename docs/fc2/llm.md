# LLM clients and rewards

An `LLMClient` actor names a model and an endpoint. Placement controls who runs the server. Any rank can call `chat_completion` on its own asyncio loop while that actor is active. The actor owns what every caller shares: request defaults, the image policy, retries and the connection pools.

## Use an existing server

In the [NFT example](../../examples/fc2/nft.jsonc), replace the brightness actor with this declaration under the same `reward` name. Keep it in the sampling placement.

```jsonc
{
  "type": "llm",
  "model": "Qwen/Qwen3-VL-4B-Instruct",  // default "auto": the first id of GET /models, asked once per rank
  // "api_key_env": "VLM_API_KEY",
  "endpoint": "http://127.0.0.1:8000/v1"
}
```

Set `entry.rollout.reward` to a scorer that uses the client.

```jsonc
{
  "type": "vision",
  "llm": "reward",
  "options": {"temperature": 0, "max_tokens": 32}
}
```

Each caller must be able to reach the URL. FC2 leaves server startup, shutdown and residency to the operator. Each process owns its HTTP connections and reads the optional bearer token from its environment.

## Spread requests over several servers

```jsonc
{
  "type": "llm",
  "endpoint": ["http://node-a:8000/v1", "http://node-b:8000/v1"],  // same model; taken in turn from the rank's position
  // "retries": 2,                   // after connection errors and 408, 409, 425, 429, 5xx
  // "capacity_wait_timeout": 1800,  // seconds of gateway capacity answers, which cost no retry
  // "timeout": 120                  // seconds per attempt
}
```

Retries back off from 1 s, doubling to 30 s, with jitter. A gateway that answers 429 or 503 with `Retry-After` and the error `{"type": "capacity", "code": "capacity_unavailable"}` has no free server; the request waits about `Retry-After` and tries again until `capacity_wait_timeout` runs out. Other statuses raise `aiohttp.ClientResponseError` carrying the start of the body. A retried request may already have run on the server.

## Set request defaults and the image policy

```jsonc
{
  "type": "llm",
  "endpoint": "http://127.0.0.1:8000/v1",
  "options": {"temperature": 0, "max_tokens": 3584, "enable_thinking": false, "top_p": 0.95}
  // "blend_background": "auto",   // RGBA over black or white by brightness, "checkerboard" or [r, g, b]
  // "image_multiple_of": 16,
  // "image_max_pixels": 1048576   // larger images shrink to about this; smaller ones keep their size
}
```

`options` are the defaults of every request. A caller's `ChatOptions` override them field by field, and a field left at null inherits. `max_tokens` is 2048 when neither sets it. `enable_thinking` becomes `chat_template_kwargs.enable_thinking` unless `chat_template_kwargs` already holds one. Other keys, such as `top_p`, go into the request body as they are. Tasks and scorers pass images unchanged; `image_url` applies the policy, so one model sees the same encoding from every caller.

## Share a GPU with a managed server

Install vLLM in a separate environment and set `endpoint.executable` to its CLI path, or put `vllm` on PATH. Use this actor declaration instead of the URL version.

```jsonc
{
  "type": "llm",
  "model": "Qwen/Qwen3-VL-4B-Instruct",  // a managed server needs the model id
  "endpoint": {
    "executable": "vllm",
    "args": ["--max-model-len", "4096", "--gpu-memory-utilization", "0.35"],
    "sleep_mode": true
  }
}
```

In a multi-rank job put `"reward":{"ranks":[1]}` in the sampling placement for one server on rank 1. Every selected GPU rank owns an independent server. A string placement defaults to all GPU ranks. A call goes to the caller's own server when it has one, otherwise to the placement's ranks in turn. Each subprocess sees just its owner's GPU and starts with its own distributed environment. Managed servers use HTTP over private Unix sockets and require a single node with a common temporary directory. For multi-node jobs use a reachable external URL. A list `endpoint` holds URLs only: an actor owns one managed server per hosting rank.

```mermaid
sequenceDiagram
    participant Owner as Owner device thread
    participant Server as vLLM process
    participant A as Rank 0 loop
    participant B as Rank 1 loop
    Owner->>Server: Start and wait for health, or wake
    par Independent requests
        A->>Server: POST /v1/chat/completions
        Server-->>A: Completion
    and
        B->>Server: POST /v1/chat/completions
        Server-->>B: Completion
    end
    Note over A,B: Entries join requests and reach the placement boundary
    Owner->>Server: POST /sleep?level=1
```

The first load starts an awake server. Leaving the placement puts it into [level 1 sleep](https://docs.vllm.ai/en/stable/features/sleep_mode/). Returning wakes the same process. Budget for the other resident actors and CPU storage for sleeping weights. The development endpoints used for sleep are confined to the private socket. With `sleep_mode: false` the server stays resident until runtime shutdown. In Lookahead, keep the client in the fixed placement throughout training. FC2 passes a [shutdown timeout](https://docs.vllm.ai/en/stable/cli/serve/#--shutdown-timeout) of 10 seconds to allow worker cleanup.

## Call from a program

```python
from flow_control.fc2.llm import ChatOptions, LLMClient
from flow_control.fc2.llm.messages import image_part, messages, reply, text_part, turns
from flow_control.fc2.runtime import ActorName, Config

class Rewrite(Config):
    llm: ActorName[LLMClient]
    options: ChatOptions = ChatOptions(temperature=0.6, max_tokens=128)  # over the actor's options

    async def rewrite(self, text: str, image: Tensor) -> str:
        llm = self.llm.get()
        url = await llm.image_url(image)  # [1, C, H, W] in [0, 1], RGB or RGBA, any device
        result = await llm.chat_completion(messages(text, [url], "Rewrite."), self.options)
        return reply(result)  # after the last </think>; strip_think=False keeps the raw text

    async def compare(self, a: str, b: str) -> str:  # parts in an explicit order
        sent = turns([text_part("Source:"), image_part(a), text_part("Edited:"), image_part(b)])
        return reply(await self.llm.get().chat_completion(sent), strip_think=False)
```

`messages(prompt, urls, system_prompt)` puts the images before the text, and sends the plain prompt without images. `parse_llm_json_output(text)` reads the last JSON value after the last `</think>`: the last fenced block, else the last balanced object or array, parsed with json5; it returns None when nothing parses.

The method returns the full non-streaming response. The actor supplies the model and the request defaults, and the caller supplies the messages. The call uses the current rank's connection pool directly. `max_concurrency` bounds a rank's requests in flight to one managed server, or to all URLs of `endpoint` together, before JSON encoding. A call checks placement before every attempt, so a queued call sees the placement in effect when it gets a slot. Sessions close on their own loop after task cleanup. Actor shutdown stops only the processes FC2 started.

## Add a reward

- Register a frozen `BaseScorer` with `scorer_registry`. Its `score(row)` returns a scalar or a tuple with one value per entry in its `weights` property. The rollout supplies a temporary `clean_image` alongside the row's prompt and candidate fields. Only numeric rewards are retained. `VisionScorer` sends a PNG and the prompt and expects a numeric reply.
- For a model that scores rows, implement `RewardModel` as an actor: `score_batch(rows)` on the device thread, and `fields` for the row keys it reads. A string `entry.rollout.reward` names that actor through `ActorScorer`. The base exports `score` with `@rpc`.
- Register a `BaseJudge` with `judge_registry` for pairwise comparisons. Its `judge(a, b)` returns a preference probability. The [round-robin program](rollouts.md#built-in-programs) owns pairing. It calls `prepare(row)` once per candidate to reuse representations across games. The built-in `VisionJudge` accepts two images per chat completion.
