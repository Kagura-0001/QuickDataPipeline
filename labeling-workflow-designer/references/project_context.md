# Project Context Workflow

Use this reference when the user points to an annotation project directory.

## Expected Project Inputs

New projects should use this standard layout:

```text
<project>/
  label.md
  project.toml
  inputs/
    sources/
    parts/
  workflow/
  runtime/
    runtime.yaml
  env/
  runs/
    pilot/
  production/
  output/
```

`label.md` is free-form. Read it as natural language and infer the task, labels, output expectations, quality constraints, and model preferences. Do not require a fixed template.

`inputs/sources/` contains raw candidate records, copied source references, symlinks, or source manifests. `inputs/parts/` is reserved for `$labeling-shard-runner`; workflow design should create the directory but not populate full-scale parts. Existing projects may still use `input/`; inspect it and either keep it as a documented legacy source or normalize references into `inputs/sources/`.

`workflow/` contains prompts, configs, schemas, dataset plugins, parsers, and stage code. `runtime/runtime.yaml` is the single user-edited runtime placeholder; pilot configuration fills it later. `production/` is reserved for shard preparation and one-click production scripts.

## Required Discovery

Before generating code:

- list relevant files under `inputs/`, `input/`, or the user-provided equivalent
- sample small records from text/json/jsonl/csv/parquet when practical
- identify likely ID fields, text fields, media path fields, and metadata fields
- check whether media paths are absolute, relative, or remote
- estimate or count record count when cheap
- summarize the inferred input shape

## Generation Principles

- Generate only the code/config needed for the current task.
- Create the standard scaffold early so later skills do not recreate incompatible layouts.
- Keep `project.toml` at project root. Do not put it under `env/`, `runtime/`, or the EvalSwift++ vendor tree.
- Put source inputs under `inputs/sources/` when creating new files. Leave `inputs/parts/` empty until `$labeling-shard-runner` runs.
- Put placeholders, not final model/runtime decisions, in `runtime/runtime.yaml`.
- Prefer project-local files over modifying `vendor/EvalSwiftpp`.
- Use vendored EvalSwift++ as the execution framework and reference implementation.
- Include at most a placeholder pilot command or small sample entrypoint.
- Keep full-scale sharding and machine orchestration out of this skill.

## Standard Project Outputs

Prefer these paths for generated artifacts:

```text
project.toml
env/setup_env.sh
env/activate_env.sh
runtime/runtime.yaml
runtime/export_runtime_env.py
workflow/prompts/
workflow/configs/
workflow/schemas/
workflow/plugins/
workflow/parsers/
workflow/workflow.yaml
runs/pilot/
production/
output/
```

Use different names only when preserving an existing project is less risky than normalizing it. If you keep legacy names, document the compatibility mapping in `project.toml` or `workflow/workflow.yaml`.
