# Environment Layout

Use a named venv:

```text
~/.venv/<project>-evalswiftpp
```

Generate project-local environment helpers:

```text
env/
  setup_env.sh
  activate_env.sh
  env_report.txt
runtime/
  .env.pilot
  runtime_pilot.yaml
run_pilot.sh
```

## setup_env.sh Pattern

```bash
#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_NAME="$(basename "$PROJECT_ROOT")"
VENV_DIR="${VENV_DIR:-$HOME/.venv/${PROJECT_NAME}-evalswiftpp}"
EVALSWIFTPP_ROOT="${EVALSWIFTPP_ROOT:-$PROJECT_ROOT/labeling-workflow-designer/vendor/EvalSwiftpp}"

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

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_NAME="$(basename "$PROJECT_ROOT")"
VENV_DIR="${VENV_DIR:-$HOME/.venv/${PROJECT_NAME}-evalswiftpp}"
EVALSWIFTPP_ROOT="${EVALSWIFTPP_ROOT:-$PROJECT_ROOT/labeling-workflow-designer/vendor/EvalSwiftpp}"

source "$VENV_DIR/bin/activate"
export PYTHONPATH="$PROJECT_ROOT:$EVALSWIFTPP_ROOT:${PYTHONPATH:-}"

: "${MODEL:?set MODEL to a model path or HF id}"
: "${NPROC_PER_NODE:?set NPROC_PER_NODE to GPUs for this pilot}"

cd "$EVALSWIFTPP_ROOT"
NPROC_PER_NODE="$NPROC_PER_NODE" uv run --active --no-sync evalswiftpp eval --config "$PROJECT_ROOT/runtime/runtime_pilot.yaml"
```
