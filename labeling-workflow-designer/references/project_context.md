# Project Context Workflow

Use this reference when the user points to an annotation project directory.

## Expected Project Inputs

Prefer these conventions, but do not fail if names differ:

```text
<project>/
  label.md
  input/
```

`label.md` is free-form. Read it as natural language and infer the task, labels, output expectations, quality constraints, and model preferences. Do not require a fixed template.

`input/` contains candidate records or media. Inspect real files before writing workflow code.

## Required Discovery

Before generating code:

- list relevant files under `input/`
- sample small records from text/json/jsonl/csv/parquet when practical
- identify likely ID fields, text fields, media path fields, and metadata fields
- check whether media paths are absolute, relative, or remote
- estimate or count record count when cheap
- summarize the inferred input shape

## Generation Principles

- Generate only the code/config needed for the current task.
- Prefer project-local files over modifying `vendor/EvalSwiftpp`.
- Use vendored EvalSwift++ as the execution framework and reference implementation.
- Include a pilot command or script that runs a small sample.
- Keep full-scale sharding and machine orchestration out of this skill.

## Common Project Outputs

These are examples, not requirements:

```text
prompts/
configs/
schemas/
plugins/
run_pilot.sh
workflow.yaml
```

Use different names if they better fit the existing project.
