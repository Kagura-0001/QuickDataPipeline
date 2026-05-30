# Runtime Parameter Groups

Configure these as groups, not isolated flags.

## Model

- `MODEL` or per-stage `MODEL_STAGE*`
- `MODEL_TYPE`
- `USE_HF`
- `LOAD_ARGS`
- adapters or LoRA paths

## Parallelism

- `NPROC_PER_NODE`
- `NNODES`
- `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT` only for multi-node
- `VLLM_TP`
- derived `DP = NPROC_PER_NODE * NNODES / VLLM_TP`

Prefer TP only as large as needed for model/context fit.

## vLLM Capacity

- `VLLM_MAX_MODEL_LEN`
- `VLLM_GPU_MEMORY_UTILIZATION`
- `VLLM_MAX_NUM_SEQS`
- `MAX_NUM_BATCHED_TOKENS`
- `WRITE_BATCH_SIZE`

Long-context and multimodal tasks usually need lower `VLLM_MAX_NUM_SEQS`.

## Multimodal

- `VLLM_LIMIT_MM_PER_PROMPT`
- `VLLM_MM_PROCESSOR_CACHE_GB`
- frame/image count policy

## Generation

- `TEMPERATURE`
- `MAX_NEW_TOKENS`
- parser or schema constraints
