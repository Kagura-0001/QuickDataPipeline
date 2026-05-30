# Runtime Confirmation

Use this reference after the static workflow code has been generated.

## Static Design First

Do not block early workflow design just because the user has not provided the final model or machine resources. Generate the project-local workflow code with placeholders and environment-variable overrides.

Do not invent final values for:

- model path or HF id
- `model_type`
- adapter path
- GPU count
- GPU memory class
- `NPROC_PER_NODE`
- `NNODES`
- tensor parallel size
- derived data parallel size
- maximum context length

## Placeholder Style

In shell scripts, require critical unknowns:

```bash
: "${MODEL:?set MODEL to a local path or HF id}"
: "${NPROC_PER_NODE:?set NPROC_PER_NODE to GPUs used by this job}"
: "${VLLM_TP:=1}"
: "${VLLM_MAX_MODEL_LEN:=32768}"
: "${VLLM_GPU_MEMORY_UTILIZATION:=0.80}"
: "${VLLM_MAX_NUM_SEQS:=16}"
: "${MAX_NUM_BATCHED_TOKENS:=30000}"
```

Use stage-specific names when stages may use different models:

```bash
: "${MODEL_STAGE1:?set MODEL_STAGE1}"
: "${MODEL_STAGE2:?set MODEL_STAGE2}"
```

## Confirmation Table

At the end of the design turn, present a table like:

```text
Stage  Model env       Backend  GPUs env         TP  DP        Max len  Max seqs  Batched tok  MM limit
s1     MODEL_STAGE1    vllm     NPROC_PER_NODE   1   GPUs/TP   32768    16        30000        image:8
s2     MODEL_STAGE2    vllm     NPROC_PER_NODE   1   GPUs/TP   32768    8         30000        image:32
```

Also list:

- values inferred from user/project context
- values still required from the user
- recommended starting values and why
- risks that pilot should validate

After the user confirms, update `.env`, runtime YAML, or run scripts with the confirmed values.
