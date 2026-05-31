# Runtime Confirmation

Use this reference after the static workflow code has been generated.

## Static Design First

Do not block early workflow design just because the user has not provided the final model or machine resources. Generate the project-local workflow code and scaffold with placeholders. New projects should use `runtime/runtime.yaml` as the single runtime file; existing projects may keep `runtime/runtime_pilot.yaml` for compatibility.

Do not invent final values for:

- model path or HF id
- `model_type`
- adapter path
- GPU count
- GPU memory class
- local fallback `nproc_per_node`
- local fallback `nnodes`
- tensor parallel size
- derived data parallel size
- maximum context length

## Runtime YAML Style

Create a single placeholder runtime YAML used later by `$labeling-pilot-configurator`:

```yaml
models:
  stage1:
    local_path: null
    hf_id: null
    model_type: null
    use_hf: null
    adapters: []

parallelism:
  nproc_per_node: null
  nnodes: null
  node_rank: env:NODE_RANK
  master_addr: env:MASTER_ADDR
  master_port: env:MASTER_PORT
  tensor_parallel_size: null

vllm_capacity:
  max_model_len: null
  gpu_memory_utilization: null
  max_num_seqs: null
  max_num_batched_tokens: null

generation:
  temperature: null
  max_new_tokens: null
  structured_output: null
```

`nproc_per_node` and `nnodes` may later become local fallback values after user confirmation. Launcher environment values such as `NPROC_PER_NODE` and `NNODES`, including mapped Arnold variables, must override them. Cluster-only values such as rank, master address, and master port should normally stay as `env:...`.

Use stage-specific model keys when stages may use different models.

## Confirmation Table

At the end of the design turn, present a table like:

```text
Stage  Model key     Backend  GPUs fallback  NNODES fallback  TP  DP        Max len  Max seqs  Batched tok  MM limit
s1     model.stage1  vllm     8              1                2   env/TP    32768    16        30000        image:8
s2     model.stage2  vllm     8              1                2   env/TP    32768    8         30000        image:32
```

Also list:

- values inferred from user/project context
- values still required from the user
- recommended starting values and why
- risks that pilot should validate

After the user confirms, `$labeling-pilot-configurator` updates only `runtime/runtime.yaml` with runtime values, unless an existing project explicitly uses `runtime/runtime_pilot.yaml`. Do not split model/vLLM configuration across `.env` files, shell exports, and run scripts.
