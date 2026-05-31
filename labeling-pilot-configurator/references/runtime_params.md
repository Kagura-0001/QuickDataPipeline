# Runtime Parameter Groups

Configure these in `runtime/runtime.yaml`, not as scattered shell exports. Existing projects may use `runtime/runtime_pilot.yaml` only when that compatibility path is already established.

## Model

- `MODEL` or per-stage `MODEL_STAGE*`
- `MODEL_TYPE`
- `USE_HF`
- `LOAD_ARGS`
- adapters or LoRA paths
- chat template or template backend
- thinking/reasoning controls

Never infer a concrete model value from local discovery. Scanning `~/models` may produce candidates, but unconfirmed values must remain unset placeholders.

After the model is confirmed, use `references/model_inference_research.md` before setting model-specific inference fields.

## Parallelism

- `NPROC_PER_NODE`
- `NNODES`
- `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT` only for multi-node
- `VLLM_TP`
- derived `DP = NPROC_PER_NODE * NNODES / VLLM_TP`

Prefer TP only as large as needed for model/context fit.

Accept `NPROC_PER_NODE`, `NNODES`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT` from the launcher environment. If Arnold variables are present, map them to those EvalSwift++/torchrun variables. Do not ask the user to manually export launcher-injected values.

Do not choose GPU count, TP, DP, or context limits from hardware discovery alone. Present detected resources and ask for confirmation before writing final pilot values. Runtime YAML may use `env:NPROC_PER_NODE` for platform-provided values.

`runtime/runtime.yaml` may contain user-controlled local fallback values:

```yaml
parallelism:
  nproc_per_node: 8
  nnodes: 1
  node_rank: env:NODE_RANK
  master_addr: env:MASTER_ADDR
  master_port: env:MASTER_PORT
  tensor_parallel_size: 2
```

Launcher environment values override `nproc_per_node` and `nnodes` fallbacks. Cluster-only fields such as `node_rank`, `master_addr`, and `master_port` should stay `env:...`.

## vLLM Capacity

- `VLLM_MAX_MODEL_LEN`
- `VLLM_GPU_MEMORY_UTILIZATION`
- `VLLM_MAX_NUM_SEQS`
- `MAX_NUM_BATCHED_TOKENS`
- `WRITE_BATCH_SIZE`

`VLLM_MAX_NUM_SEQS` controls active request concurrency inside each engine. If it is too low, long-prefill or multimodal jobs can underfill GPUs and show large utilization gaps. Increase it gradually until throughput stops improving or OOM appears.

`MAX_NUM_BATCHED_TOKENS` caps scheduled tokens per engine step. It interacts with `VLLM_MAX_NUM_SEQS`, context length, and multimodal token budgets.

`WRITE_BATCH_SIZE` is outer flush/feed granularity. It affects result writes, EvalSwift++ sharding, and how many rows are offered to DP groups, but it is usually not the main OOM driver. Warn when `WRITE_BATCH_SIZE` or stage chunk size is smaller than derived DP.

Long-context and multimodal tasks need empirical tuning. Start conservative, then use pilot timing, OOM logs, and GPU utilization to adjust.

## Multimodal

- `VLLM_LIMIT_MM_PER_PROMPT`
- `VLLM_MM_PROCESSOR_CACHE_GB`
- frame/image count policy
- image/video token budgets such as `IMAGE_MAX_TOKEN_NUM` and `VIDEO_MAX_TOKEN_NUM`

Vision token budgets often dominate cost. Record the approximate token count per prompt and the equivalent resized image/frame policy when possible.

Prefer batch/random-access-friendly video decoding and online prefetch. Avoid writing many intermediate frame files to shared filesystems unless the user explicitly wants a reusable disk cache.

## Generation

- `TEMPERATURE`
- `TOP_P`
- `TOP_K`
- `REPETITION_PENALTY`
- `MAX_NEW_TOKENS`
- parser or schema constraints
- stop words or stop token ids
- JSON/schema/regex constraints
- response prefix or code-fence handling
