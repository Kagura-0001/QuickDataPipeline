# Pilot Validation

A pilot validates that the static workflow can run with the chosen runtime.

## Minimal Checks

- venv activates.
- `python`, `uv`, `torch`, `vllm`, and EvalSwift++ are importable or invokable.
- project-local plugin code imports.
- dataset adapter can load a small sample.
- rendered records contain expected `messages`, media fields, and `pp_meta`.
- EvalSwift++ command starts with the selected backend.
- output JSONL is created.
- model responses parse into the expected structure.

## Pilot Size

Use the smallest sample that catches integration bugs:

- text: 5-20 rows
- image: 3-10 rows
- video: 1-5 rows

## Report

Summarize:

- command run
- sample count
- parse success rate
- representative failures
- OOM or context errors
- parameter changes recommended before full run
