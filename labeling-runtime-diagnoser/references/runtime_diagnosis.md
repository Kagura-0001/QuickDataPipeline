# Runtime Diagnosis Runbook

## First Commands

Use project-specific paths when available.

```bash
cat runs/<run_id>/run.env
python -m json.tool runs/<run_id>/workflow/timing.json
grep -nE "args: EvalArguments|tensor_parallel|max_num_seqs|max_num_batched_tokens|limit_mm|input_cache|timer|stage:|OOM|Traceback|NCCL|Chunked prefill" runs/<run_id>/logs/pipeline.log
```

For GPU/rank behavior:

```bash
nvidia-smi pmon -s um -c 20
nvidia-smi --query-compute-apps=gpu_bus_id,pid,process_name,used_memory --format=csv
ps -eo pid,ppid,stat,lstart,cmd | grep -E "torch.distributed.run|run_.*pipeline|vllm|evalswift"
tr '\0' '\n' < /proc/<PID>/environ | grep -E "RANK|LOCAL_RANK|WORLD_SIZE|CUDA_VISIBLE_DEVICES|MASTER"
```

## Decision Rules

### Startup Dominates

Symptoms:

- engine init appears before each stage
- stage runtime is comparable to startup
- logs show repeated model loading or vLLM engine initialization

Action:

- use a persistent engine when stages share a model/backend
- avoid relaunching vLLM between stages

### Shared Filesystem or Cache Dominates

Symptoms:

- GPU utilization low while stage waits on dataset/cache/media preparation
- many small files written to a shared/network filesystem
- non-master ranks wait on cache readiness

Action:

- put necessary caches under `$HOME/.cache/<project>` or local scratch
- disable rendered input cache when in-memory records are feasible
- keep final results/logs on shared storage

### Media Decode Dominates

Symptoms:

- timer shows chunk/prefetch or dataset build dominates
- CPU busy, GPU low
- video frame reads are serial or cv2-style scan loops

Action:

- use batch/random-access-friendly decoders such as decord when available
- prefetch the next chunk while vLLM runs the current chunk
- avoid per-frame shared-filesystem writes

### DP Underfill

Symptoms:

- `global DP = world_size / TP` is larger than per-batch or per-chunk rows
- progress bars show only one or few samples per DP group
- many GPUs have memory allocated but little work

Action:

- increase write batch or chunk size enough to feed DP groups
- do not mistake this for a vLLM OOM parameter
- for very small pilots, interpret utilization cautiously

### vLLM Underfill or Long-Prompt Tail

Symptoms:

- model stage dominates timing
- per-engine active requests are small
- `max_num_seqs` is very low
- GPU utilization has regular gaps or TP pairs show imbalance in sampled utilization

Action:

- increase `max_num_seqs` gradually while watching OOM and throughput
- consider increasing `max_num_batched_tokens` if token scheduling is the cap
- reduce image/frame count or image/video token budget if OOM appears

### OOM

Likely drivers:

- `max_num_seqs`
- `max_num_batched_tokens`
- max model length and KV cache
- images/videos per prompt
- image/video token budgets
- model size, TP, and GPU memory utilization

Usually not primary:

- `write_batch_size`, unless it changes how many requests are fed to the engine at once

Action:

- lower `max_num_seqs` first when active concurrency caused the failure
- lower image/video token budgets or frame/image counts for multimodal encoder OOM
- lower `max_num_batched_tokens` when scheduler packs too many prompt tokens
- lower GPU memory utilization when fragmentation or non-vLLM processes compete for memory

### Rank or TP Suspicion

Do not rely on progress bars alone. Some stacks only show progress or gather results on rank `rank % TP == 0`.

Verify:

- `world_size`, TP, and derived DP
- NCCL rank to CUDA device mapping
- PID environment variables
- whether low-utilization GPUs still show kernels in `nvidia-smi pmon`

If only a subset of ranks has work, inspect dataset sharding. If all ranks have memory and periodic kernels, suspect underfill, synchronization, or driver-rank work rather than missing data.
