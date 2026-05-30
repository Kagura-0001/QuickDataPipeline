# EvalSwift++ vLLM Notes

Vendored EvalSwift++ root inside this skill repository:

`vendor/EvalSwiftpp`

Use the vendored code for exact interfaces and examples. The original local source used to create the vendor copy was:

`/mnt/bn/strategy-mllm-train/intern/users/weisong/repo/omni/EvalSwiftpp`

## Backend Policy

Use only:

- `--infer_backend vllm`
- `--infer_backend video_o3_vllm` for video-o3 observation workflows

Avoid `transformers` in this skill.

## Distributed Behavior

EvalSwift++ reads these env vars and launches torchrun for `infer` and `eval`:

```bash
NPROC_PER_NODE
NNODES
NODE_RANK
MASTER_ADDR
MASTER_PORT
```

For vLLM inside EvalSwift++:

```text
global_world_size = NPROC_PER_NODE * NNODES
data_parallel_size = global_world_size / vllm_tensor_parallel_size
```

For annotation workloads, prefer independent data shards over multi-node torchrun unless a model cannot fit on one machine or the user explicitly asks for multi-node execution.

## Direct vLLM Arguments

EvalSwift++ inherits ms-swift `VllmArguments`. These can be set directly:

```bash
--vllm_gpu_memory_utilization 0.80
--vllm_tensor_parallel_size 1
--vllm_pipeline_parallel_size 1
--vllm_enable_expert_parallel False
--vllm_max_num_seqs 256
--vllm_max_model_len 32768
--vllm_disable_custom_all_reduce True
--vllm_enforce_eager False
--vllm_limit_mm_per_prompt '{"image": 4}'
--vllm_max_lora_rank 16
--vllm_enable_prefix_caching True
--vllm_quantization null
--vllm_reasoning_parser null
--vllm_disable_cascade_attn False
--vllm_mm_processor_cache_gb 8
--vllm_speculative_config null
--vllm_engine_kwargs '{"max_num_batched_tokens": 30000}'
```

## Capacity Group

Set these together:

```yaml
capacity:
  vllm_max_model_len: 32768
  vllm_gpu_memory_utilization: 0.80
  vllm_max_num_seqs: 256
  max_num_batched_tokens: 30000
  write_batch_size: 1024
```

Tradeoffs:

- Larger `vllm_max_model_len` consumes more KV cache and reduces concurrency.
- Larger `vllm_max_num_seqs` increases scheduled sequences but can overcommit memory on long-context or multimodal tasks.
- `max_num_batched_tokens` is passed through `--vllm_engine_kwargs` and controls the continuous batching token budget.
- For long-context or video tasks, reduce `vllm_max_num_seqs` before increasing TP.
- Prefer the smallest TP that fits the model and context; use DP for labeling throughput.
- Treat these as recommended starting values until the user confirms model and hardware resources.

## Command Template

```bash
NPROC_PER_NODE=<GPU_COUNT> \
uv run --no-sync evalswiftpp eval \
  --model <MODEL> \
  --model_type <MODEL_TYPE_IF_NEEDED> \
  --use_hf True \
  --infer_backend vllm \
  --dataset_pp <DATASET_PP> \
  --use_evalswiftpp_cache True \
  --val_dataset_shuffle True \
  --temperature 0 \
  --vllm_gpu_memory_utilization 0.80 \
  --vllm_tensor_parallel_size <TP> \
  --vllm_max_model_len 32768 \
  --vllm_max_num_seqs 256 \
  --vllm_engine_kwargs '{"max_num_batched_tokens": 30000}' \
  --write_batch_size 1024
```
