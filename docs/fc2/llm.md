# LLM clients and rewards

An `LLMClient` actor names a model and an endpoint. Placement controls who runs the server. Any rank can call `chat_completion` on its own asyncio loop while that actor is active.

## Use an existing server

In the [NFT example](../../examples/fc2/nft.jsonc), replace the brightness actor with this declaration under the same `reward` name. Keep it in the sampling placement.

```jsonc
{
  "type": "llm",
  "model": "Qwen/Qwen3-VL-4B-Instruct",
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

## Share a GPU with a managed server

Install vLLM in a separate environment and set `endpoint.executable` to its CLI path, or put `vllm` on PATH. Use this actor declaration instead of the URL version.

```jsonc
{
  "type": "llm",
  "model": "Qwen/Qwen3-VL-4B-Instruct",
  "endpoint": {
    "executable": "vllm",
    "args": ["--max-model-len", "4096", "--gpu-memory-utilization", "0.35"],
    "sleep_mode": true
  }
}
```

In a multi-rank job put `"reward":{"ranks":[1]}` in the sampling placement for one server on rank 1. Every selected GPU rank owns an independent server. A string placement defaults to all GPU ranks. Each subprocess sees just its owner's GPU and starts with its own distributed environment. Managed servers use HTTP over private Unix sockets and require a single node with a common temporary directory. For multi-node jobs use a reachable external URL.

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
from flow_control.fc2.runtime import ActorName, Config

class Rewrite(Config):
    llm: ActorName[LLMClient]
    options: ChatOptions = ChatOptions(temperature=0.6, max_tokens=128)

    async def rewrite(self, text: str) -> str:
        result = await self.llm.get().chat_completion(
            [{"role": "user", "content": text}], self.options
        )
        return result["choices"][0]["message"]["content"]
```

The method returns the full non-streaming response. `ChatOptions` accepts provider extensions. The actor supplies the model and the caller supplies the messages. The call uses the current rank's connection pool directly. `max_concurrency` limits requests per caller per endpoint before JSON encoding. A queued call checks placement again when it acquires a slot. Sessions close on their own loop after task cleanup. Actor shutdown stops only the processes FC2 started.

## Add a reward

- Register a frozen `BaseScorer` with `scorer_registry`. Its `score(row)` returns a scalar or a tuple with one value per entry in its `weights` property. The rollout supplies a temporary `clean_image` alongside the row's prompt and candidate fields. Only numeric rewards are retained. `VisionScorer` sends a PNG and the prompt and expects a numeric reply.
- For a model that scores rows, implement `RewardModel` as an actor: `score_batch(rows)` on the device thread, and `fields` for the row keys it reads. A string `entry.rollout.reward` names that actor through `ActorScorer`. The base exports `score` with `@rpc`.
- Register a `BaseJudge` with `judge_registry` for pairwise comparisons. Its `judge(a, b)` returns a preference probability. The [round-robin program](rollouts.md#built-in-programs) owns pairing. It calls `prepare(row)` once per candidate to reuse representations across games. The built-in `VisionJudge` accepts two images per chat completion.
