# Environment Layout

Use the scaffold produced by `$labeling-workflow-designer`: a project-root manifest and a named venv outside the project.

```text
<project>/project.toml
~/.venv/<project>-evalswiftpp
```

Generate project-local environment helpers:

```text
project.toml
env/
  setup_env.sh
  activate_env.sh
  env_report.txt
runtime/
  runtime.yaml
  export_runtime_env.py
runs/
  pilot/
    run_pilot.sh
```

## project.toml Contract

`project.toml` belongs at the annotation project root. It records how the pilot environment should be created and where runtime files live. Do not confuse it with vendored EvalSwift++ `pyproject.toml`.

The file should already exist. If it is missing, report that `$labeling-workflow-designer` did not create the standard scaffold, then create the minimal manifest only if continuing is useful.

Minimum shape:

```toml
[project]
name = "<project>"
venv = "~/.venv/<project>-evalswiftpp"
evalswiftpp_root = "labeling-workflow-designer/vendor/EvalSwiftpp"

[environment]
manager = "uv"
python = "python3"
sync = "uv sync --active"

[runtime]
config = "runtime/runtime.yaml"
```

Rules:

- `project.venv` must resolve under `$HOME/.venv/`.
- Do not place virtual environments inside the annotation project.
- Keep model and vLLM values in `runtime/runtime.yaml`, not in `project.toml`.
- Existing projects may use `runtime/runtime_pilot.yaml`; keep it only as an explicit compatibility choice.

## Single Runtime Config

`runtime/runtime.yaml` is the only user-edited runtime config for new projects. Do not ask the user to edit `.env.pilot` or export a separate list of vLLM variables.

When model or runtime values are not confirmed, keep them as `null`. Use YAML values for user-controlled local fallback, and `env:VAR` for values that should come from the launcher:

```yaml
models:
  stage1:
    local_path: null
    hf_id: null
    model_type: null
    use_hf: null
    load_args: null
    adapters: []
    chat_template: null
    enable_thinking: null
    structured_output: null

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
```

`nproc_per_node` and `nnodes` above may be local fallback values after user confirmation. If the launcher injects `NPROC_PER_NODE` or `NNODES`, those environment values must win over the YAML fallback. `node_rank`, `master_addr`, and `master_port` are cluster-distributed fields and should normally be `env:...`.

Run scripts must reject missing required values at execution time with `: "${VAR:?message}"`, after the export helper has read YAML and platform env.

## Platform Env Mapping

The export helper should preserve existing launcher variables and map common training-platform variables before applying YAML fallbacks:

```text
ARNOLD_WORKER_GPU -> NPROC_PER_NODE
ARNOLD_WORKER_NUM -> NNODES
ARNOLD_ID -> NODE_RANK
ARNOLD_WORKER_0_HOST -> MASTER_ADDR
first ARNOLD_WORKER_0_PORT -> MASTER_PORT
```

Do not tell the user to manually export these values when they are supplied by the launcher.

Precedence:

```text
existing launcher env / mapped Arnold env > runtime/runtime.yaml fallback
```

## setup_env.sh Pattern

```bash
#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_NAME="$(basename "$PROJECT_ROOT")"
VENV_DIR="${VENV_DIR:-$HOME/.venv/${PROJECT_NAME}-evalswiftpp}"
EVALSWIFTPP_ROOT="${EVALSWIFTPP_ROOT:-$PROJECT_ROOT/labeling-workflow-designer/vendor/EvalSwiftpp}"
PROJECT_TOML="$PROJECT_ROOT/project.toml"

case "$VENV_DIR" in
  "$HOME"/.venv/*) ;;
  *) echo "VENV_DIR must be under $HOME/.venv: $VENV_DIR" >&2; exit 2 ;;
esac

[[ -f "$PROJECT_TOML" ]] || { echo "missing scaffold file: $PROJECT_TOML" >&2; exit 2; }

python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
python -m pip install -U pip uv
cd "$EVALSWIFTPP_ROOT"
uv sync --active
```

## run_pilot.sh Pattern

```bash
#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROJECT_NAME="$(basename "$PROJECT_ROOT")"
VENV_DIR="${VENV_DIR:-$HOME/.venv/${PROJECT_NAME}-evalswiftpp}"
EVALSWIFTPP_ROOT="${EVALSWIFTPP_ROOT:-$PROJECT_ROOT/labeling-workflow-designer/vendor/EvalSwiftpp}"

case "$VENV_DIR" in
  "$HOME"/.venv/*) ;;
  *) echo "VENV_DIR must be under $HOME/.venv: $VENV_DIR" >&2; exit 2 ;;
esac

[[ -f "$PROJECT_ROOT/project.toml" ]] || { echo "missing $PROJECT_ROOT/project.toml" >&2; exit 2; }

source "$VENV_DIR/bin/activate"
export PYTHONPATH="$PROJECT_ROOT:$EVALSWIFTPP_ROOT:${PYTHONPATH:-}"

RUNTIME_CONFIG="${RUNTIME_CONFIG:-$PROJECT_ROOT/runtime/runtime.yaml}"
eval "$("$VENV_DIR/bin/python" "$PROJECT_ROOT/runtime/export_runtime_env.py" "$RUNTIME_CONFIG")"

: "${MODEL:?set model local_path or hf_id in runtime/runtime.yaml}"
: "${NPROC_PER_NODE:?NPROC_PER_NODE must come from launcher/platform env or runtime YAML fallback}"
: "${TP:?set parallelism.tensor_parallel_size in runtime/runtime.yaml}"

cd "$EVALSWIFTPP_ROOT"
NPROC_PER_NODE="$NPROC_PER_NODE" uv run --active --no-sync evalswiftpp eval --config "$RUNTIME_CONFIG"
```
