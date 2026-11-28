# mlx-tinker

**Proof-of-concept local Tinker backend for Apple Silicon that can actually keep learning.** Run Qwen3.5 locally on a MacBook, plug it into an agent runtime, and do continual RL updates from real agent trajectories.

`mlx-tinker` implements the [Tinker API](https://docs.tinker.ai) on top of Apple's [MLX](https://github.com/ml-explore/mlx) framework. The interesting part is not just local inference: this repo now has working local continual-learning loops for both **OpenClaw** and **Hermes Agent**, with reward flowing back into local PPO-style updates on Apple Silicon.

## Local Continual RL on a MacBook

In the validated OpenClaw setup below, WildClawBench task containers run OpenClaw, OpenClaw-RL scores the resulting trajectories, and `mlx-tinker` applies PPO updates locally on a MacBook.

- The plotted run is an end-to-end local OpenClaw loop -> tasks sourced from WildClawBench.
- In that run, the system completed 32 PPO steps and scored 39 trajectories locally.
- Reward moves off the floor and positive-reward steps start appearing in the back half of training.
- The same local stack also supports live continual learning from real agent sessions.
- This work was validated on an M4 MacBook Pro with 24GB unified memory.

![WildClawBench RL](assets/wcb_openclaw_rl_learning.png)

The currently validated OpenClaw-RL dependency is the fork branch `ojus1/OpenClaw-RL@codex/qwen35-openclaw-tinker`. `mlx-tinker` bootstraps that automatically in the managed OpenClaw path, so you do not need to wait for upstream PR timing to use the local-learning stack.

For multi-turn Qwen3.5 sessions, `mlx-tinker` can reuse **in-memory prefix snapshots** that contain both attention KV and recurrent state. Repeated system prompts, tool schemas, and conversation history can reuse a snapshot and process only the remaining tokens. The hybrid cache works with **4-bit KV quantization**. Disk-backed transcript caching is available for models whose caches support trimming, and **gradient checkpointing** reduces training memory. [Local performance benchmark](#benchmark-local-inference-and-training)

## Choose Your Integration

### OpenClaw

This is the most complete path today. It has the best onboarding story and the most thorough validation.

<details>
<summary>OpenClaw Requirements And First Install</summary>

- macOS with Apple Silicon
- Python 3.12+
- `uv`
- `git`
- `node`
- Docker Desktop

Recommended models:

- `Qwen/Qwen3.5-4B` on 24GB+ Macs
- `Qwen/Qwen3.5-0.8B` on smaller-memory Macs

Install the repo:

```bash
git clone https://github.com/ojus1/mlx-tinker.git
cd mlx-tinker
uv sync
```

Then start the managed local-learning stack:

```bash
uv run python -m mlx_tinker openclaw setup --model Qwen/Qwen3.5-4B
```

The first run downloads the model, clones the required external repos into `.external/` (`OpenClaw` and the supported `OpenClaw-RL` fork), and builds the local OpenClaw gateway image, so expect it to take a few minutes.

That one command starts three pieces:

- native `mlx-tinker` inference + training backend
- native OpenClaw-RL proxy/trainer
- Dockerized OpenClaw gateway

It also patches OpenClaw to use the stable local model alias `mlx-tinker-local/local-primary`, installs the RL header plugin, and stores managed runtime state under `~/.openclaw/mlx-tinker/`.

</details>

<details>
<summary>New OpenClaw Users</summary>

```bash
uv run python -m mlx_tinker openclaw setup --model Qwen/Qwen3.5-4B
uv run python -m mlx_tinker openclaw status
```

After setup:

- OpenClaw is available on the local gateway port shown by `status`
- the default model already points at the local learning backend
- local webchat/CLI sessions stay inline instead of trying to route through outbound messaging tools

</details>

<details>
<summary>Existing OpenClaw Users</summary>

Run the same command:

```bash
uv run python -m mlx_tinker openclaw setup --model Qwen/Qwen3.5-4B
```

The managed setup preserves your existing OpenClaw installation:

- it backs up the current `~/.openclaw/openclaw.json`
- it keeps your channels, other agent settings, and workspace defaults intact
- it only switches the model/backend path over to the managed local-learning stack

</details>

<details>
<summary>OpenClaw Service Commands</summary>

```bash
uv run python -m mlx_tinker openclaw status
uv run python -m mlx_tinker openclaw logs --service all
uv run python -m mlx_tinker openclaw start
uv run python -m mlx_tinker openclaw stop
```

</details>

### Hermes Agent

It is not yet a one-command managed onboarding experience like OpenClaw.

Validated today:

- live RL with `Hermes Agent -> Hermes RL bridge -> mlx-tinker`
- new-user flow on a fresh `HERMES_HOME`
- existing-user / resumed-session flow on a persisted `HERMES_HOME`
- end-to-end local training on `Qwen/Qwen3.5-2B`

Not yet claimed:

- end-to-end Hermes `combine`
- end-to-end Hermes `opd`
- polished Docker-managed Hermes onboarding

<details>
<summary>Hermes Requirements And First Install</summary>

- macOS with Apple Silicon
- Python 3.12+
- `uv`
- `git`

Install `mlx-tinker`:

```bash
git clone https://github.com/ojus1/mlx-tinker.git
cd mlx-tinker
uv sync
```

Clone the Hermes fork with the minimal live-RL header patch:

```bash
git clone https://github.com/ojus1/hermes-agent.git .external/hermes-agent
git -C .external/hermes-agent checkout codex/mlx-tinker-live-rl
```

For the currently validated Hermes PoC settings, start the local stack like this:

```bash
MODEL_NAME='Qwen/Qwen3.5-2B' \
HERMES_RL_MAX_CONTEXT_TOKENS=2048 \
HERMES_RL_LORA_RANK=8 \
bash scripts/run_hermes_rl.sh
```

That helper starts:

- native `mlx-tinker`
- the Hermes RL bridge at `http://127.0.0.1:30050/v1`
- a local training loop listening for Hermes traffic

</details>

<details>
<summary>New Hermes Users</summary>

Point Hermes at a fresh home directory:

```bash
HERMES_HOME=~/hermes-poc-new \
HERMES_RL_ENABLED=1 \
HERMES_RL_PROXY_BASE_URL=http://127.0.0.1:30050/v1 \
uv run --directory .external/hermes-agent python run_agent.py \
  --model hermes-local \
  --base_url http://127.0.0.1:30050/v1 \
  --api_key hermes-local
```

</details>

<details>
<summary>Existing Hermes Users</summary>

Keep your current Hermes home and point Hermes at the bridge:

```bash
HERMES_HOME=~/.hermes \
HERMES_RL_ENABLED=1 \
HERMES_RL_PROXY_BASE_URL=http://127.0.0.1:30050/v1 \
uv run --directory .external/hermes-agent python run_agent.py \
  --model hermes-local \
  --base_url http://127.0.0.1:30050/v1 \
  --api_key hermes-local
```

</details>

The live-learning signal is header-based, not transcript scraping. Main Hermes model calls are tagged with `X-Session-Id`, `X-Hermes-Outer-Turn-Id`, `X-Hermes-Step-Index`, `X-Turn-Type`, and `X-Hermes-Request-Id`, which lets the bridge reconstruct multi-step tool-use trajectories, dedupe retries, and score turns against the next state.

## How To Tell Learning Is Actually Happening

Serving and training are separate things, so the right thing to check is the proxy/trainer log.

### OpenClaw

```bash
uv run python -m mlx_tinker openclaw logs --service proxy
```

Look for lines like:

- `submitted session=...`
- `drained 1 groups`
- `forward_backward`
- `optim_step`

OpenClaw training records are written under:

- `~/.openclaw/mlx-tinker/records/conversations.jsonl`
- `~/.openclaw/mlx-tinker/records/prm_scores.jsonl`

### Hermes Agent

```bash
tail -f /tmp/hermes_rl_bridge.log
tail -f /tmp/hermes_mlx_tinker.log
```

Look for the same progression:

- `submitted session=...`
- `prm_eval_score=...`
- `step 1: forward_backward`
- `step 1: optim_step`
- `training complete`

One important nuance for both integrations: the current RL path scores a turn against the **next state**, so a single isolated one-turn chat will not train immediately. Once the same session gets a follow-up user turn, the previous turn can be scored and submitted into PPO.

The Hermes bridge keeps accepting rollouts during batch collection, PRM scoring, and `forward_backward`. Before `optim_step`, it pauses new rollouts and drains in-flight sampling, then resumes with the updated sampling client. A bounded queue retains ready groups and filters samples that exceed the configured policy lag.

## Important Configs For Real Multi-Turn Use

If you want the local agent loop to feel good on longer sessions, these are the knobs that matter most:

- `--max-context-tokens` on the RL side controls how much context each training datum keeps before truncation.
- `--prefix-cache-memory-mb` sets the memory budget for Qwen3.5 hybrid prefix snapshots (default `256`).
- `--prefix-cache-disk-limit-gb` sets the disk budget for models with trimmable transcript caches.
- `--kv-cache-bits` and `--kv-cache-group-size` control KV-cache quantization for inference.
- `--quantized-kv-start` controls when KV-cache quantization begins.
- `--checkpoints` controls where LoRA checkpoints and prefix-cache artifacts are stored.
- `--max-batch-size` and `--cycle-ms` are the backend scheduling knobs.
- `--max-train-batch-tokens` caps the padded token count when grouping multiple training examples into a microbatch (default `4096`).

Current validated defaults:

- OpenClaw managed path:
  - RL batch size: `1`
  - RL max context tokens: `8192`
  - gateway bind: `lan`
- Hermes PoC path:
  - model: `Qwen/Qwen3.5-2B`
  - LoRA rank: `8`
  - RL batch size: `1`
  - RL max context tokens: `2048`

## Use mlx-tinker as a Plain Tinker Backend

If you do not want the OpenClaw stack and only want a local Tinker-compatible server, that path still works too:

```bash
uv run python -m mlx_tinker --model Qwen/Qwen3.5-0.8B
```

Then point the normal Tinker SDK at `localhost`:

```bash
python -c "
import tinker
client = tinker.ServiceClient(base_url='http://localhost:8080', api_key='local')
print(client.healthz())
"
```

## Tinker Compatibility is Real

The only change is `base_url`. Everything else — training loops, RL pipelines, checkpointing, sampling — is identical:

```python
import tinker

# Tinker (official):  client = tinker.ServiceClient()
# mlx-tinker:
client = tinker.ServiceClient(base_url="http://localhost:8080", api_key="local")

# Create a QLoRA training client
training = await client.create_lora_training_client_async(
    base_model="Qwen/Qwen3.5-4B", rank=8
)

# SFT training loop
for batch in train_data:
    await training.forward_backward_async(batch, loss_fn="cross_entropy")
    await training.optim_step_async(tinker.AdamParams(learning_rate=1e-4))

# Get a sampling client from the trained model
sampler = await training.save_weights_and_get_sampling_client_async()
response = await sampler.sample_async(
    prompt=tinker.ModelInput.from_ints(prompt_tokens),
    num_samples=1,
    sampling_params=tinker.SamplingParams(temperature=0.0, max_tokens=128),
)
print(tokenizer.decode(response.sequences[0].tokens))
```

**RL works too** — importance sampling, PPO, the full loop:

```python
# RL: sample rollouts, compute rewards, train with advantages
sampler = await training.save_weights_and_get_sampling_client_async()
rollouts = await sampler.sample_async(prompt, num_samples=8,
    sampling_params=tinker.SamplingParams(temperature=0.8, max_tokens=128))

rewards = [compute_reward(seq) for seq in rollouts.sequences]
advantages = [r - sum(rewards) / len(rewards) for r in rewards]

rl_batch = [build_rl_datum(seq, advantage) for seq, advantage in zip(rollouts.sequences, advantages)]
await training.forward_backward_async(rl_batch, loss_fn="importance_sampling")
await training.optim_step_async(tinker.AdamParams(learning_rate=5e-5))
```

### Full REST Client & Checkpoint Lifecycle (`RestClient`)

In addition to training and sampling, `mlx-tinker` provides 100% parity with Tinker's `RestClient` for training run monitoring, checkpoint management, and artifact export:

```python
rest_client = client.create_rest_client()

# Inspect training runs and metadata
runs = await rest_client.list_training_runs_async(limit=10)
run_info = await rest_client.get_training_run_async(training.model_id)

# Query checkpoints and weights info via virtual tinker:// URIs
checkpoints = await rest_client.list_checkpoints_async(training.model_id)
weights_info = await rest_client.get_weights_info_by_tinker_path_async(
    "tinker://run-1/weights/step-10"
)

# Manage checkpoint visibility and expiration TTL
await rest_client.publish_checkpoint_from_tinker_path_async(
    "tinker://run-1/weights/step-10"
)
await rest_client.set_checkpoint_ttl_from_tinker_path_async(
    "tinker://run-1/weights/step-10", ttl_seconds=86400
)

# Export or download checkpoint archive (.tar.gz)
archive_info = await rest_client.get_checkpoint_archive_url_from_tinker_path_async(
    "tinker://run-1/weights/step-10"
)
```

## 1:1 Tinker Cloud API Parity Roadmap (Achieved for Tinker SDK v0.31.0+)

To achieve 100% 1:1 parity with the latest Tinker Cloud API (Tinker SDK v0.31.0+), the following roadmap organizes the completed features across six sequential phases:

### Phase 1: Schema & Data Model Alignment (Pydantic Models)
- [x] **`SaveWeightsRequest`**: Make `path` optional (`path: str | None = None`) and add `ttl_seconds: int | None = None`.
- [x] **`LoadWeightsResponse`**: Add missing `path: str | None = None`.
- [x] **`SessionHeartbeatResponse`**: Return standard `type: Literal["session_heartbeat"] = "session_heartbeat"` instead of empty dict `{}`.
- [x] **`TrainingRun`**: Align fields with official SDK (`training_run_id`, `base_model`, `model_owner`, `is_lora`, `corrupted`, `lora_rank`, `last_request_time`, `last_checkpoint`, `last_sampler_checkpoint`, `user_metadata`).
- [x] **`Checkpoint`**: Align fields with official SDK (`checkpoint_id`, `checkpoint_type`, `time`, `tinker_path`, `size_bytes`, `public`, `expires_at`).
- [x] **`Cursor`**: Add `total_count: int` to pagination cursor.
- [x] **`WeightsInfoResponse`**: Add `train_attn`, `train_mlp`, `train_unembed` fields.
- [x] **`retrieve_future` Failure Category**: Align error category enum to `Literal["unknown", "server", "user"]` (replace non-standard `"execution_error"`).
- [x] **RestClient Response Models**: Align `GetSamplerResponse`, `GetSessionResponse`, `ListSessionsResponse`, and `CheckpointArchiveUrlResponse`.

### Phase 2: `tinker://` Virtual URI & Checkpoint Path System
- [x] **URI Encoder / Decoder**: Implement bidirectional mapping between `tinker://<model_id>/weights/<checkpoint_id>` (and `.../sampler_weights/...`) and the local filesystem path under `checkpoints_base / <model_id> / <checkpoint_id>`.
- [x] **`save_weights` & `save_weights_for_sampler`**: Return standard `tinker://` URI paths in response instead of local absolute disk paths.
- [x] **`load_weights` Path Resolution**: Teach `_validate_checkpoint_path` to resolve both `tinker://` URIs and local paths safely.

### Phase 3: Sampler & Weight Metadata Endpoints
- [x] **`GET /api/v1/samplers/{sampler_id}`**: Query `SamplingSessionDB` and return `GetSamplerResponse(sampler_id, base_model, model_path)`. Enables `sampling_client.get_base_model()` and `sampling_client.get_tokenizer()`.
- [x] **`POST /api/v1/weights_info`**: Accept `{"tinker_path": str}`, inspect local checkpoint metadata, and return `WeightsInfoResponse`. Enables `service_client.create_training_client_from_state(path)`.

### Phase 4: Training Run & Checkpoint Management REST API (`RestClient`)
- [x] **`GET /api/v1/training_runs/{training_run_id}`**: Query `ModelDB` and return single `TrainingRun`.
- [x] **`GET /api/v1/training_runs`**: Paginated listing of training runs with `limit`, `offset`, and cursor support (`TrainingRunsResponse`).
- [x] **`GET /api/v1/training_runs/{model_id}/checkpoints`**: List all checkpoints for a specific run (`CheckpointsListResponse`).
- [x] **`GET /api/v1/checkpoints`**: Global paginated list of all user checkpoints across runs.
- [x] **`DELETE /api/v1/training_runs/{model_id}/checkpoints/{checkpoint_id}`**: Delete checkpoint from DB and disk.
- [x] **`POST /api/v1/training_runs/{model_id}/checkpoints/{checkpoint_id}/publish`**: Manage checkpoint public visibility.
- [x] **`DELETE /api/v1/training_runs/{model_id}/checkpoints/{checkpoint_id}/publish`**: Unpublish public checkpoint.
- [x] **`PUT /api/v1/training_runs/{model_id}/checkpoints/{checkpoint_id}/ttl`**: Update checkpoint expiration TTL.

### Phase 5: Sessions & Checkpoint Archive Downloads
- [x] **`GET /api/v1/sessions/{session_id}`**: Return associated `training_run_ids` and `sampler_ids` (`GetSessionResponse`).
- [x] **`GET /api/v1/sessions`**: Paginated session IDs (`ListSessionsResponse`).
- [x] **`GET /api/v1/training_runs/{model_id}/checkpoints/{checkpoint_id}/archive`**: Implement 302 Redirect with `Location` header pointing to checkpoint `.tar.gz` archive download.
- [x] **`GET /api/v1/archives/{archive_id}/download`**: Stream `.tar.gz` archive containing adapter weights and configuration.

### Phase 6: Wire & Protocol Parity with Tinker SDK v0.31.0+
- [x] **Client Handshake Endpoints**: `POST /api/v1/client/config` & `client/dynamic_config` to eliminate 404 client startup blocks.
- [x] **Protobuf Wire Protocol**: Decode incoming binary `application/x-protobuf` with optional `zstd` compression on `forward_backward`.
- [x] **Protobuf Output Serialization**: Encode binary protobuf responses for `retrieve_future` on `ForwardBackwardOutput` and `SampleResponse`.
- [x] **Sampling Sequence Tracking**: Populate `sample_sequence_ids` on `UntypedAPIFuture` and `SampleResponse` to satisfy SDK assertions.
- [x] **Forward-Only Evaluation**: Support `forward_only=True` via `forward_async` for evaluation without gradient tracking overhead.
- [x] **Automated SDK Test Suite**: Live-server test suite (`scripts/test_tinker_sdk_compat.py`) covering 100% of public methods in `ServiceClient`, `TrainingClient`, `SamplingClient`, and `RestClient`.

## Benchmark: Local Inference and Training

Before-and-after measurements on an Apple M2 Ultra with `Qwen/Qwen3.5-0.8B`, MLX 0.32.3, and MLX-LM 0.32.0. Training uses 4-bit QLoRA at rank 4. The baseline is commit [`335b556`](https://github.com/ojus1/mlx-tinker/commit/335b556adfb42d4bab2a08c0861f744b95f7d1fd).

![Local Qwen3.5 benchmark chart comparing request latency, mixed-length training throughput, and peak MLX memory before and after the optimizations.](assets/benchmark_local_paths.png)

| Workload | Before | After | Change |
|---|---:|---:|---:|
| Follow-up after a 2,048-token prompt | 298 ms | 38 ms | 7.9× faster |
| Four rollouts from one prompt | 1,177 ms | 758 ms | −36% |
| Four staggered sampling requests, p95 time to completion | 1,052 ms | 673 ms | −36% |
| Short sampling request on an idle server | 113 ms | 40 ms | −65% |
| Mixed-length training throughput | 137.1 tok/s | 221.2 tok/s | +61% |
| Mixed-length training peak MLX memory | 29.3 GiB | 7.7 GiB | −74% |
| Equal-length training throughput | 509.0 tok/s | 501.5 tok/s | −1.5% |
| PPO step with four stochastic rollouts, backward pass, and optimizer update | 1,405 ms | 1,339 ms | −4.7% |

The mixed-length batch contains sequences of 32, 64, 128, and 768 tokens. The equal-length batch contains four 256-token sequences. The staggered and idle API measurements use unquantized KV (`--kv-cache-bits 0`), which enables continuous batching. Prefix reuse and multi-rollout measurements use 4-bit KV. The PPO measurement covers the local backend step with fixed advantages.

Reported times are medians except where marked p95. The benchmark uses three measured repeats per workload, five for PPO, and 12 requests for idle latency. The staggered p95 is calculated across 12 request completions.

<details>
<summary>Reproduce the local benchmark</summary>

Run from the repository root with `Qwen/Qwen3.5-0.8B` already in the local model cache. The [benchmark runner](scripts/benchmark_local_paths.py) writes per-run JSON.

```bash
baseline_dir=$(mktemp -d)
git archive 335b556 | tar -x -C "$baseline_dir"

for mode in backend api ppo; do
    repeats=3
    if [ "$mode" = ppo ]; then
        repeats=5
    fi
    PYTHONPATH="$baseline_dir" uv run python scripts/benchmark_local_paths.py \
        --mode "$mode" --repeats "$repeats" --output "before-$mode.json"
    PYTHONPATH=. uv run python scripts/benchmark_local_paths.py \
        --mode "$mode" --repeats "$repeats" --output "after-$mode.json"
done
```

</details>

## Benchmark: Tinker (official) vs mlx-tinker

50-step SFT on WikiSQL with QLoRA (rank-8, 4-bit quantization, batch_size=2):

![SFT Benchmark](assets/benchmark_sft_comparison.png)

| Metric | Tinker (official) 4B | mlx-tinker 4B (M4 MBP 24GB) | mlx-tinker 9B (M4 MBP 24GB) |
|--------|:----------------------:|:-----------------------------:|:-----------------------------:|
| Initial loss | 22.34 | 24.23 | 17.90 |
| Final loss | 0.07 | 0.43 | 0.01 |
| Avg step time | 3.7s | 5.3s | 8.7s |
| Total train time | 184s | 267s | 436s |
| Post-train eval accuracy | 33% | 30% | 29% |

Both backends converge on WikiSQL SFT with comparable accuracy. mlx-tinker trades some per-step speed for running entirely on your Mac — no cloud costs, no network latency, your data stays local. And Tinker (official) doesn't even support 9B — mlx-tinker lets you train larger models that the cloud can't.

## Features

### QLoRA with Gradient Checkpointing

4-bit quantized base model with LoRA adapters. Gradient checkpointing recomputes activations during the backward pass to reduce memory usage.

### Five Loss Functions

| Loss | Use Case | Formula |
|------|----------|---------|
| `cross_entropy` | SFT | `(-logp * w).sum()` |
| `importance_sampling` | Off-policy RL | `-(ratio * adv).sum()` |
| `ppo` | PPO-clip | `-min(ratio*adv, clip(ratio)*adv).sum()` |
| `cispo` | Conservative IS | `-(sg(clip(ratio)) * logp * adv).sum()` |
| `dro` | Direct Reward Opt | `-(logp*adv - 0.5*beta*(logp-old_lp)^2).sum()` |

All losses use **sum reduction** to match Tinker's official formulas.

### Supported Models

Non-MoE Qwen3.5 family:

| Model | Status |
|-------|:------:|
| Qwen/Qwen3.5-0.8B | Tested |
| Qwen/Qwen3.5-2B | Tested |
| Qwen/Qwen3.5-4B | Tested |
| Qwen/Qwen3.5-9B | Tested |
| Tesslate/OmniCoder-9B | Tested |

### Batched Multi-Threaded LoRA Training Acceleration

Built on `mlx >= 0.32.0` and `mlx-lm >= 0.32.0`, `mlx-tinker` features dynamic request batch coalescing in both the scheduler and compute backend:

- **Batch Request Coalescing**: `forward_backward_batch` and `forward_batch` group compatible queued requests and use length buckets to limit padding before running the Metal compute passes.
- **Per-Sequence Loss Isolation**: Even when coalesced into a single compute graph, per-sequence logprobs and exact per-sequence `loss:sum` metrics are tracked and returned accurately.
- **Asynchronous Gradient Evaluation**: Evaluates gradient trees using `mx.async_eval` during accumulation cycles to prevent main thread blocking.
- **Pure Forward Evaluation**: Supports `forward_only=True` execution (via `training.forward_async`), evaluating losses without allocating gradient accumulation structures.

### Dual Wire Protocol: JSON & Binary Protobuf (with Zstd)

Full wire parity with Tinker SDK v0.31.0+ includes dual wire protocol support:

- **Transparent Handshake**: Handles `POST /api/v1/client/config` and `client/dynamic_config` to avoid 404 client startup blocks.
- **Binary Protobuf Deserialization**: Seamlessly decodes incoming `application/x-protobuf` requests on `forward_backward`, including multi-chunk token streams and `zstd`-compressed payloads.
- **Binary Protobuf Responses**: Delivers `retrieve_future` results serialized in protobuf wire format when requested by the client, minimizing JSON serialization overhead for large token sequences and logprobs.
- **Sequence ID Tracking**: Ensures `sample_sequence_ids` are populated in async futures and responses to satisfy strict client-side assertions.

### Dynamic Stop Sequences & Early Autoregressive Stopping

Autoregressive inference incorporates token-level early stopping:

- **Token Resolution**: `resolve_stop_tokens` maps client string sequences (`stop`, `stop_strings`) as well as tokenizer EOS tokens (`<|im_end|>`, `<|endoftext|>`) directly into token IDs.
- **Zero Generation Drift**: Both native Tinker `sample`/`asample` and OpenAI-compatible `/v1/chat/completions` terminate generation immediately upon encountering a stop token, returning accurate `finish_reason: "stop"` and avoiding trailing token bleed.

### Virtual `tinker://` Storage & Artifact Export

All checkpoints adhere to Tinker's official URI scheme:

- **Bidirectional Mapping**: Automatically resolves `tinker://<model_id>/weights/<checkpoint_id>` and `tinker://<model_id>/sampler_weights/<checkpoint_id>` to local storage paths.
- **Metadata Introspection**: Inspect checkpoint rank, target attention, MLP, and unembedding modules via `/api/v1/weights_info`.
- **Archive Export**: Generates and streams `.tar.gz` checkpoint archives on demand via `/api/v1/archives/{archive_id}/download`.

### Transcript Prefix Cache Stability

Multi-turn agent inference leverages disk-backed transcript caching with prompt echo and duplicate token protection:

- Validated prompt cache trimming ensures prefixes are cleanly separated from uncached completion tails.
- Avoids prompt token echoing during multi-turn prefix reuse.

### OpenAI-Compatible Inference

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "default", "messages": [{"role": "user", "content": "Hello!"}]}'
```

## Architecture

```
tinker.ServiceClient / RestClient / OpenAI Clients
                     |
       FastAPI Server (api/)         34+ endpoints, JSON + Protobuf wire (zstd)
                     |
       Async Engine (engine/)        100ms polling cycles, coalesced request batching
                     |
       MLX Backend (backend/)        QLoRA, batched training, inference, virtual URI
                     |
       Apple Silicon (Metal GPU)     Unified memory, async evaluation
```

- **API layer** — FastAPI server with 34+ Tinker-compatible endpoints, Protobuf wire decoding/serialization, session and checkpoint management, and OpenAI-compatible completions.
- **Engine** — Async scheduler with barrier awareness (optim_step waits for forward_backward) and batch request coalescing (`forward_backward_batch`, `forward_batch`).
- **Backend** — MLX compute: `nn.value_and_grad` with `mx.async_eval`, KV-cache inference with stop-token resolution, chunked cross-entropy, 8-bit Adam optimizer, and `tinker://` virtual URI mapping.

## Run the Tests

```bash
# Unit tests (fast, no model download needed for most)
uv run pytest tests/ -k "not stress and not cookbook"

# Tinker SDK v0.31.0+ end-to-end compatibility suite (100% of SDK methods against live server)
uv run pytest scripts/test_tinker_sdk_compat.py -v

# Phase 1-6 cloud parity test suite
uv run pytest tests/test_phase*.py -v

# SFT + RL cookbook tests (downloads Qwen3.5-0.8B, ~5 min)
uv run pytest tests/cookbook/ -m cookbook -v

# Full benchmark
uv run python scripts/run_benchmark.py --mlx-only --sft-steps 50
```

All 10 cookbook tests and all 11 comprehensive SDK parity tests pass, verifying 100% compatibility across `ServiceClient`, `TrainingClient`, `SamplingClient`, and `RestClient`.

## Requirements

- macOS with Apple Silicon (M1/M2/M3/M4)
- Python 3.12+
- `mlx >= 0.32.0` and `mlx-lm >= 0.32.0`
- Developed and tested on a M4 MacBook Pro 24GB

## Project Structure

```
mlx_tinker/
  api/        FastAPI server + 34+ Tinker endpoints + OpenAI compat + Protobuf wire codec
  engine/     Async request scheduler + dispatcher with batch request coalescing
  backend/    MLX training, batched forward/backward, inference, QLoRA, loss functions, virtual URI
  db/         SQLModel ORM with async SQLite (WAL mode)
  types.py    Tinker-compatible enums and data types
  config.py   Pydantic configuration
tests/
  test_phase1_models_alignment.py          Phase 1: Pydantic schemas alignment
  test_phase2_tinker_uri.py                Phase 2: Virtual tinker:// URI resolver
  test_phase3_sampler_weights_info.py      Phase 3: Sampler & weights metadata
  test_phase4_training_runs_checkpoints.py Phase 4: Training runs & checkpoints REST API
  test_phase5_sessions_and_archive.py      Phase 5: Sessions & archive streaming
  test_phase6_sdk_verification.py          Phase 6: High-level SDK verification
  cookbook/                                SFT + RL end-to-end workflow tests
  stress/                                  Cross-framework parity tests (MLX vs PyTorch)
scripts/
  test_tinker_sdk_compat.py   100% coverage live test suite for Tinker SDK v0.31.0+
  bootstrap_openclaw_rl.sh    Optional advanced helper for standalone wrapper scripts
  run_benchmark.py            Optional benchmark runner
  generate_readme_plot.py     Optional README asset generator
  generate_wcb_readme_plot.py Optional WildClawBench plot generator
```


## Proof Of Concept Status

This repo should be read as a **working proof of concept**, not a fully productized local-agent platform yet.

What is honestly validated today:

- **OpenClaw**:
  - managed local setup
  - live continual RL from real sessions
  - WildClawBench local RL runs on a MacBook
  - short `combine` runs validated against the `mlx-tinker` backend
- **Hermes Agent**:
  - live continual RL from real sessions
  - fresh-user and resumed-session flows validated locally on `Qwen/Qwen3.5-2B`
  - resumed-session RL header fix validated end to end

What is still rough:

- Hermes is still a **PoC integration**, not yet a polished one-command managed product like OpenClaw.
- Hermes record persistence is not fully cleaned up yet; today the bridge logs are the source of truth for successful training runs.
- Hermes `opd` / `combine` codepaths exist, but they have **not** been end-to-end validated in this repo yet.

## Built-in LoRA UI

The server now ships with a built-in LoRA web UI for browsing exported adapters, checking training statistics, inspecting live in-memory LoRAs, and downloading saved LoRAs as `.zip` bundles.

Start the server as usual, then open [`/ui/loras`](http://127.0.0.1:8000/ui/loras) in your browser. If you run the API on a different host or port, use that same base URL with the `/ui/loras` path.

The UI is backed by the same API server and scans the checkpoints tree directly, so it can surface nested sampler exports, DB-backed training stats, and built-in download actions without any extra frontend build step.

![Built-in LoRA web UI](assets/web_ui.jpg)
