# Optional Workflow and Stage Schema

Use these shapes only when a structured YAML workflow is useful. Do not force this schema when project-local Python/config files are clearer.

## workflow.yaml

```yaml
workflow_id: string
version: 1
description: string
owner: string | null
data_pool:
  name: string
  path: string | null
  modality: text | image | video | mixed
  size_estimate: int | null
  input_schema: schemas/input.schema.json
global_defaults:
  framework: evalswiftpp
  backend: vllm
  evalswiftpp_root: labeling-workflow-designer/vendor/EvalSwiftpp
  runtime_config: runtime/runtime.yaml
  source_root: inputs/sources
  part_root: inputs/parts
  run_root: runs
  output_root: output/${workflow_id}
  default_entrypoint: eval
stages:
  - stage_id: s1_example
    config: stages/s1_example.yaml
    depends_on: []
quality_plan:
  pilot_size: int
  review_policy: string
  acceptance_checks:
    - string
open_decisions:
  - string
```

## Stage Config

```yaml
stage_id: s1_example
purpose: string
backend: vllm | video_o3_vllm
entrypoint: eval | infer
evalswiftpp:
  command: evalswiftpp eval
  dataset_pp: string | null
  dataset_plugin:
    exists: bool
    registry_name: string | null
    implementation_file: string | null
    required_methods:
      - build_dataset
      - calc_metric
  answer_parser:
    required: bool
    registry_name: string | null
  cache:
    use_evalswiftpp_cache: bool
    cache_key_fields:
      - string
model:
  path: string | null
  hf_id: string | null
  model_type: string | null
  use_hf: bool | null
  load_args: bool | null
  adapters: []
prompt:
  path: prompts/s1_example.md
  output_format: json
input:
  source_stage: null | string
  val_dataset: string | null
  source_path: inputs/sources/example.jsonl | null
  schema: schemas/input.schema.json
  row_to_evalswiftpp:
    messages: string
    images: string | null
    videos: string | null
    audios: string | null
    label: string | null
    pp_meta: string | null
output:
  result_path: runs/pilot/s1_example/results.jsonl
  schema: schemas/s1_example.output.schema.json
  jsonl_columns:
    - response
    - messages
    - pp_meta
runtime:
  parallelism:
    nproc_per_node: int | null
    nnodes: int | null
    global_world_size: int | null
    tensor_parallel_size: int
    data_parallel_size: int | null
  capacity:
    vllm_max_model_len: int
    vllm_gpu_memory_utilization: float
    vllm_max_num_seqs: int
    max_num_batched_tokens: int
    write_batch_size: int
  generation:
    temperature: float
    max_new_tokens: int | null
  multimodal:
    vllm_limit_mm_per_prompt: object | null
    vllm_mm_processor_cache_gb: float | null
    video_frame_policy: object | null
evalswiftpp_args:
  extra: {}
dataset_adapter_spec:
  needed: bool
  notes: string
  source_format: jsonl | parquet | hf_dataset | custom
  output_dataset_columns:
    - messages
    - images
    - videos
    - audios
    - label
    - pp_meta
validation:
  pilot_sample_size: int
  expected_runtime_notes: string
  failure_modes:
    - string
```

## Stage Decomposition Patterns

- Coarse filter -> detailed label -> verifier.
- Extract candidates -> normalize output -> consistency check.
- Vision/video grounding -> textual judgment -> human review subset.
- High-recall first stage -> high-precision second stage.

Prefer fewer stages when the output is simple and cheap to verify.
