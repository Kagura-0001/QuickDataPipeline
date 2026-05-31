---
name: labeling-pilot-configurator
description: Use after a labeling workflow scaffold has been statically designed, when validating the scaffold, researching confirmed model inference requirements, filling real model paths and EvalSwift++/vLLM runtime parameters, installing a named virtual environment, running persistent pilots, and tuning pilot performance.
---

# Labeling Pilot Configurator

Use this skill after `$labeling-workflow-designer` has produced the standard project scaffold and project-local workflow code. The goal is to turn the static design into a reproducible small pilot run, then run a bounded tuning loop until the workflow is ready to freeze for production.

This is an interactive configuration stage. Do not silently choose models, hardware, or high-impact runtime defaults.

## Scope

- Configure a user-confirmed model, EvalSwift++ runtime, vLLM parameters, persistent run mode, and a named Python environment.
- Validate the existing scaffold and minimally repair missing scaffold files only after reporting the gap.
- Research confirmed model inference behavior before writing final runtime values.
- Fill or update pilot env/config/run/check files in the scaffold created by `$labeling-workflow-designer`.
- Run or prepare quick validation on a small sample, then interpret timing/OOM/GPU-utilization evidence.
- Do not generate full data sharding or multi-machine orchestration; hand that to `$labeling-shard-runner` after pilot succeeds.
- Do not create a parallel project layout. Use `project.toml`, `env/`, `runtime/`, `workflow/`, `inputs/`, `runs/`, `production/`, and `output/` in place.

## Required Environment Contract

Every pilot must keep the project manifest in the annotation project and the Python environment outside it. The manifest and runtime placeholder should already exist from `$labeling-workflow-designer`.

Validate or update this project-local manifest:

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

- Treat missing `project.toml`, `env/`, or `runtime/runtime.yaml` as a scaffold defect. Report it, then create the minimal missing file only when continuing is clearly useful.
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
- Do not choose GPU count, TP, DP, max context, batch limits, or multimodal limits without either user input or a clearly documented local fallback placeholder.
- Before generating final runnable pilot files, summarize unresolved decisions and ask the user when any model or hardware value is still unknown.

Allowed without confirmation:

- Validate the scaffold, inspect local configs, create missing non-destructive scaffold repairs, update `env/setup_env.sh`, `env/activate_env.sh`, `runtime/export_runtime_env.py`, and validation scripts.
- Inspect Python, `uv`, CUDA/GPU visibility, EvalSwift++ imports, workflow files, and local model directories.

Not allowed without confirmation:

- Write a concrete `MODEL`, per-stage model, adapter, LoRA, `VLLM_TP`, `VLLM_MAX_MODEL_LEN`, or batch/capacity value into generated pilot files.
- Write concrete `NPROC_PER_NODE` or `NNODES` values unless they are explicitly marked as local fallback values that launcher-provided environment variables may override.
- Run a model-backed pilot.
- Interpret local discovery as approval. A discovered local model is only a candidate, not a default.

## Workflow

1. Locate project artifacts:
   - project root
   - `project.toml`
   - `label.md`
   - `inputs/` or equivalent
   - workflow code produced by `$labeling-workflow-designer`
   - `labeling-workflow-designer/vendor/EvalSwiftpp`
   - `runtime/runtime.yaml`, or legacy `runtime/runtime_pilot.yaml` if the project already uses it

2. Read static design:
   - generated prompts/configs/plugins/parsers
   - runtime confirmation table if present
   - unresolved model/runtime placeholders
   - scaffold path mapping

3. Confirm model and resources:
   - use user-provided model/runtime values when present
   - if values are missing, inspect only enough to present options
   - ask before selecting any model or hardware-dependent runtime value
   - keep unconfirmed values as placeholders with shell guards
   - do not proceed from candidate discovery to final runtime values in the same step unless the user has already confirmed them

4. Research model inference behavior:
   - after the user confirms a model path or HF id, perform current web research unless the user forbids network access
   - inspect local model config, tokenizer, processor, generation config, and chat template when available
   - collect model-specific thinking/reasoning controls, chat template behavior, structured output support, stop words, generation defaults, context/media limits, vLLM compatibility, and CUDA/NVIDIA compat requirements
   - write `runtime/model_inference_research.md` with sources and unresolved fields
   - do not rely on memory for model-specific inference parameters that may have changed

5. Configure model and runtime:
   - model path or HF id per stage
   - `model_type`, `use_hf`, `load_args`, adapters
   - launcher/platform parallelism variables, TP, derived DP
   - vLLM capacity group: `max_model_len`, `gpu_memory_utilization`, `max_num_seqs`, `max_num_batched_tokens`, `write_batch_size`
   - multimodal limits and processor cache
   - generation limits
   - model-specific thinking/JSON/schema/chat-template flags from `runtime/model_inference_research.md`
   - persistent engine mode when stages share the same model/backend
   - local/in-memory input cache policy and media prefetch policy

6. Update environment and pilot files:
   - `project.toml` at project root, only to align scaffold metadata
   - `env/setup_env.sh`
   - `env/activate_env.sh`
   - `env/env_report.txt` after setup if run
   - `runtime/runtime.yaml` as the single user-edited runtime config
   - runtime export helper that converts YAML plus launcher/platform env into process env
   - `runs/pilot/run_pilot.sh` or a project-root compatibility wrapper if the existing project already uses one
   - quick output checker if useful

7. Validate pilot:
   - import EvalSwift++ and project plugins
   - render a few dataset rows into EvalSwift++ request shape
   - run tiny sample if resources and user approval allow
   - check output JSONL exists
   - check response parse/schema success
   - require timing evidence before tuning: engine init, each stage, chunk/prefetch, postprocess, output counts, parse success
   - summarize failures and suggested config changes

8. Tune by evidence:
   - if engine init dominates across stages, prefer a persistent engine instead of repeated relaunches
   - if data preparation or media decode dominates, move high-frequency cache off shared filesystems, prefer local cache or in-memory records, and add online prefetch
   - if model inference dominates, tune vLLM capacity: `max_num_seqs`, `max_num_batched_tokens`, context length, image/video token budgets, frame/image counts, and TP/DP
   - treat `write_batch_size` as flush/shard/feed granularity; do not use it as the primary OOM explanation
   - ensure each batch/chunk can feed derived DP groups; warn when `write_batch_size` or chunk size is smaller than global DP
   - after every run, give the next exact command plus the specific logs/metrics the user should inspect or paste

## Runtime Configuration Rules

- This skill may ask interactive questions because it is the runtime configuration stage.
- Keep environment identity and dependency policy in project-root `project.toml`.
- Keep all user-edited model/runtime values in `runtime/runtime.yaml`; do not split runtime configuration across `.env`, shell exports, and YAML.
- Existing projects may use `runtime/runtime_pilot.yaml`; if so, keep using it consistently and report the compatibility choice.
- Do not create `.env.pilot` for runtime parameters. A `.env` file is allowed only for local secrets or machine-specific paths that are explicitly not part of the reproducible runtime config.
- Shell helpers should read `runtime/runtime.yaml` through a small export helper, then run EvalSwift++.
- Launcher/platform variables such as `NPROC_PER_NODE`, `NNODES`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT` must be accepted from the environment. If the platform exposes Arnold variables, map `ARNOLD_WORKER_GPU` to `NPROC_PER_NODE`, `ARNOLD_WORKER_NUM` to `NNODES`, `ARNOLD_ID` to `NODE_RANK`, `ARNOLD_WORKER_0_HOST` to `MASTER_ADDR`, and the first `ARNOLD_WORKER_0_PORT` value to `MASTER_PORT`.
- `runtime/runtime.yaml` may contain user-controlled local fallback values for `nproc_per_node` and `nnodes`. Launcher-provided environment variables must override those fallback values.
- Prefer `env:NODE_RANK`, `env:MASTER_ADDR`, and `env:MASTER_PORT` for cluster-only distributed fields. Do not hard-code them in YAML.
- Generated instructions should not ask the user to manually export platform-injected values.
- Shell helpers must derive `VENV_DIR` as `$HOME/.venv/<project>-evalswiftpp` unless the user provides a valid `$HOME/.venv/...` override.
- If values are still unknown, keep shell checks such as `: "${MODEL:?set MODEL}"`.
- User confirmation is required before replacing model placeholders with concrete local paths.
- User confirmation plus model inference research is required before replacing model-specific thinking/chat-template/structured-output placeholders with concrete flags.
- Prefer smallest TP that fits; use DP for labeling throughput.
- For annotation workloads, prefer independent shards later rather than multi-node torchrun, unless the model requires multi-node execution.
- Prefer persistent vLLM/EvalSwift++ engine mode for multi-stage workflows that share a model/backend.
- Shared filesystems should hold source inputs and final outputs, not high-frequency rendered-frame or dataset caches. Use `$HOME/.cache/<project>` for necessary local caches, or keep prepared media in memory when feasible.
- Always emit auditable runtime metadata such as `run.env`, key exported vLLM args, expected/output counts, stage timings, and completion markers.
- If a pilot fails with OOM, stalls, or strange GPU utilization, use `$labeling-runtime-diagnoser` before making broad rewrites.

## Reference Files

- Read `references/env_layout.md` for required environment file conventions.
- Read `references/model_inference_research.md` after the user confirms a model path or HF id.
- Read `references/pilot_validation.md` for quick validation checks.
- Read `references/runtime_params.md` for model/vLLM parameter grouping.
- Read `references/pilot_validation.md` before declaring the pilot complete.

## Completion Output

Report:

- venv path
- project-root `project.toml` status
- scaffold status and any repairs made
- `runtime/model_inference_research.md` status and important confirmed model-specific fields
- model/runtime values and unresolved placeholders
- generated env/config/run/check files
- exact pilot command
- validation result, timing summary, and the next tuning command when needed
- whether it is ready to hand off to `$labeling-shard-runner`

Hand off to `$labeling-shard-runner` only after a pilot has validated the workflow, runtime, output path, and parse/schema checks.
