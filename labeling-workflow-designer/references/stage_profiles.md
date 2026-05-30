# Stage Profiles

These are starting points for pilot runs, not guaranteed optimal values.

## Text Short-Context Labeling

Use for classification, filtering, extraction from short records.

```yaml
runtime:
  parallelism:
    tensor_parallel_size: 1
  capacity:
    vllm_max_model_len: 8192
    vllm_gpu_memory_utilization: 0.85
    vllm_max_num_seqs: 256
    max_num_batched_tokens: 30000
    write_batch_size: 1024
  generation:
    temperature: 0
    max_new_tokens: 512
```

## Text Long-Context Labeling

Use when prompts include long documents, retrieved context, or multiple examples.

```yaml
runtime:
  parallelism:
    tensor_parallel_size: 1
  capacity:
    vllm_max_model_len: 32768
    vllm_gpu_memory_utilization: 0.80
    vllm_max_num_seqs: 128
    max_num_batched_tokens: 40000
    write_batch_size: 512
  generation:
    temperature: 0
    max_new_tokens: 1024
```

## Image or Image-Text Labeling

```yaml
runtime:
  capacity:
    vllm_max_model_len: 32768
    vllm_gpu_memory_utilization: 0.80
    vllm_max_num_seqs: 64
    max_num_batched_tokens: 30000
    write_batch_size: 256
  multimodal:
    vllm_limit_mm_per_prompt:
      image: 4
    vllm_mm_processor_cache_gb: 8
```

## Video Labeling

```yaml
runtime:
  capacity:
    vllm_max_model_len: 32768
    vllm_gpu_memory_utilization: 0.78
    vllm_max_num_seqs: 16
    max_num_batched_tokens: 30000
    write_batch_size: 128
  multimodal:
    vllm_limit_mm_per_prompt:
      video: 1
      image: 64
    vllm_mm_processor_cache_gb: 16
```

## Video-O3 Observation Workflow

Use `video_o3_vllm` only when the stage needs iterative observation/grounding.

```yaml
backend: video_o3_vllm
runtime:
  capacity:
    vllm_max_model_len: 65536
    vllm_gpu_memory_utilization: 0.75
    vllm_max_num_seqs: 8
    max_num_batched_tokens: 30000
    write_batch_size: 64
  multimodal:
    vllm_limit_mm_per_prompt:
      video: 2
      image: 64
    video_frame_policy:
      initial_num_frames: 32
      max_frames_per_round: 48
      max_rounds: 4
```
