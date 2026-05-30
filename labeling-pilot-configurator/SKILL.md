---
name: labeling-pilot-configurator
description: Use after a labeling workflow has been statically designed, when configuring real model paths, EvalSwift++/vLLM runtime parameters, named virtual environments, and quick pilot validation.
---

# Labeling Pilot Configurator

Use this skill after `$labeling-workflow-designer` has produced project-local workflow code. The goal is to turn the static design into a reproducible small pilot run, not to run the full dataset.

This is an interactive configuration stage. Do not silently choose models, hardware, or high-impact runtime defaults.

## Scope

- Configure a user-confirmed model, EvalSwift++ runtime, vLLM parameters, and a named Python environment.
- Generate or update pilot env/config/run/check files.
- Run or prepare quick validation on a small sample.
- Do not generate full data sharding or multi-machine orchestration; hand that to `$labeling-shard-runner` after pilot succeeds.

## Required Environment Contract

Every pilot must keep the project manifest in the annotation project and the Python environment outside it.

Create or update this project-local manifest:

```text
<annotation_project>/project.toml
```

Create or reuse a named venv under `~/.venv`:

```text
~/.venv/<annotation_project_name>-evalswiftpp
```

For example:

```text
~/.venv/filter_rewrite-evalswiftpp
```

Rules:

- Keep `project.toml` at the annotation project root. Do not put the project manifest inside `env/`, `runtime/`, the vendored EvalSwift++ tree, or the venv.
- Treat vendored EvalSwift++ `pyproject.toml` as an upstream dependency file, not the annotation project's manifest.
- Do not put `.venv` inside the annotation project.
- Do not create project-local virtual environments under `env/`, `runtime/`, `.venv`, or `venv`.
- Do not copy an existing `.venv`.
- Allow override via `VENV_DIR` only when it still points under `$HOME/.venv/`.
- If the venv exists, inspect whether it is usable before rebuilding.
- If a rebuild is needed, ask before deleting; otherwise create a suffixed venv such as `~/.venv/<project>-evalswiftpp-v2`.

## Required User Confirmation

Model and hardware choices are user decisions.

Rules:

- Do not choose a model path, HF id, adapter, or LoRA path unless the user explicitly provided or confirmed it.
- Local model discovery, such as scanning `~/models`, may only produce a candidate list for the user.
- Do not turn "the only local model", "the largest model", "the newest model", or "a likely compatible model" into a default.
- If no model is confirmed, keep `MODEL` or per-stage model variables unset and guarded by shell checks.
- Do not write discovered model paths into runtime YAML or run scripts without explicit confirmation.
- Do not choose GPU count, TP, DP, max context, batch limits, or multimodal limits without either user input or a clearly documented dry-run placeholder.
- Before generating final runnable pilot files, summarize unresolved decisions and ask the user when any model or hardware value is still unknown.

Allowed without confirmation:

- Create `project.toml`, `env/setup_env.sh`, `env/activate_env.sh`, placeholder `runtime/runtime_pilot.yaml`, runtime-export helper, and validation scripts.
- Inspect Python, `uv`, CUDA/GPU visibility, EvalSwift++ imports, workflow files, and local model directories.

Not allowed without confirmation:

- Write a concrete `MODEL`, per-stage model, adapter, LoRA, `NPROC_PER_NODE`, `VLLM_TP`, `VLLM_MAX_MODEL_LEN`, or batch/capacity value into generated pilot files.
- Run a model-backed pilot.
- Interpret local discovery as approval. A discovered local model is only a candidate, not a default.

## Workflow

1. Locate project artifacts:
   - project root
   - `project.toml`, creating it if missing
   - `label.md`
   - `inputs/` or equivalent
   - workflow code produced by skill1
   - `labeling-workflow-designer/vendor/EvalSwiftpp`

2. Read static design:
   - generated prompts/configs/plugins/parsers
   - runtime confirmation table if present
   - unresolved model/runtime placeholders

3. Confirm model and resources:
   - use user-provided model/runtime values when present
   - if values are missing, inspect only enough to present options
   - ask before selecting any model or hardware-dependent runtime value
   - keep unconfirmed values as placeholders with shell guards
   - do not proceed from candidate discovery to final runtime values in the same step unless the user has already confirmed them

4. Configure model and runtime:
   - model path or HF id per stage
   - `model_type`, `use_hf`, `load_args`, adapters
   - launcher/platform parallelism variables, TP, derived DP
   - vLLM capacity group: `max_model_len`, `gpu_memory_utilization`, `max_num_seqs`, `max_num_batched_tokens`, `write_batch_size`
   - multimodal limits and processor cache
   - generation limits

5. Generate environment files:
   - `project.toml` at project root
   - `env/setup_env.sh`
   - `env/activate_env.sh`
   - `env/env_report.txt` after setup if run
   - `runtime/runtime_pilot.yaml` as the single user-edited runtime config
   - runtime export helper that converts YAML plus launcher/platform env into process env
   - `run_pilot.sh`
   - quick output checker if useful

6. Validate pilot:
   - import EvalSwift++ and project plugins
   - render a few dataset rows into EvalSwift++ request shape
   - run tiny sample if resources and user approval allow
   - check output JSONL exists
   - check response parse/schema success
   - summarize failures and suggested config changes

## Runtime Configuration Rules

- This skill may ask interactive questions because it is the runtime configuration stage.
- Keep environment identity and dependency policy in project-root `project.toml`.
- Keep all user-edited model/runtime values in `runtime/runtime_pilot.yaml`; do not split runtime configuration across `.env`, shell exports, and YAML.
- Do not create `.env.pilot` for runtime parameters. A `.env` file is allowed only for local secrets or machine-specific paths that are explicitly not part of the reproducible runtime config.
- Shell helpers should read `runtime/runtime_pilot.yaml` through a small export helper, then run EvalSwift++.
- Launcher/platform variables such as `NPROC_PER_NODE`, `NNODES`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT` must be accepted from the environment. If the platform exposes Arnold variables, map `ARNOLD_WORKER_GPU` to `NPROC_PER_NODE`, `ARNOLD_WORKER_NUM` to `NNODES`, `ARNOLD_ID` to `NODE_RANK`, `ARNOLD_WORKER_0_HOST` to `MASTER_ADDR`, and the first `ARNOLD_WORKER_0_PORT` value to `MASTER_PORT`.
- Runtime YAML may contain local fallback values for launcher variables, but generated instructions should not ask the user to manually export platform-injected values.
- Shell helpers must derive `VENV_DIR` as `$HOME/.venv/<project>-evalswiftpp` unless the user provides a valid `$HOME/.venv/...` override.
- If values are still unknown, keep shell checks such as `: "${MODEL:?set MODEL}"`.
- User confirmation is required before replacing model placeholders with concrete local paths.
- Prefer smallest TP that fits; use DP for labeling throughput.
- For annotation workloads, prefer independent shards later rather than multi-node torchrun, unless the model requires multi-node execution.

## Reference Files

- Read `references/env_layout.md` for required environment file conventions.
- Read `references/pilot_validation.md` for quick validation checks.
- Read `references/runtime_params.md` for model/vLLM parameter grouping.

## Completion Output

Report:

- venv path
- project-root `project.toml` status
- model/runtime values and unresolved placeholders
- generated env/config/run/check files
- exact pilot command
- validation result or commands left for the user
- whether it is ready to hand off to `$labeling-shard-runner`

Hand off to `$labeling-shard-runner` only after a pilot has validated the workflow, runtime, output path, and parse/schema checks.
