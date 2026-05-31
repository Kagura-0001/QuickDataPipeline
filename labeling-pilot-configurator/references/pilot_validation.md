# Pilot Validation

A pilot validates that the static workflow can run with the chosen runtime.

## Minimal Checks

- project-root `project.toml` exists.
- `project.toml` venv path resolves under `$HOME/.venv/`.
- `runtime/runtime.yaml` is the single user-edited runtime config, unless the project explicitly documents legacy `runtime/runtime_pilot.yaml` compatibility.
- `runtime/model_inference_research.md` exists after model confirmation and cites sources for model-specific inference fields.
- launcher/platform variables are either present in the environment or represented as YAML fallbacks/placeholders.
- model and hardware values were explicitly provided by the user, injected by the launcher, or are still guarded placeholders.
- thinking/reasoning, chat template, structured output, stop words, context/media limits, and vLLM compatibility values are either applied from research or guarded as unresolved.
- venv activates.
- `python`, `uv`, `torch`, `vllm`, and EvalSwift++ are importable or invokable.
- project-local plugin code imports.
- dataset adapter can load a small sample.
- rendered records contain expected `messages`, media fields, and `pp_meta`.
- EvalSwift++ command starts with the selected backend.
- output JSONL is created.
- model responses parse into the expected structure.
- raw model responses are inspected for hidden/visible reasoning text, code fences, malformed JSON, truncation, and refusal/abstention behavior.
- `run.env` or equivalent runtime metadata records model, TP, derived DP, batch/token limits, cache mode, part/shard id, and expected count.
- `timing.json` or equivalent logs engine init, each stage, chunk/prefetch, postprocess, total elapsed time, and completion status.
- result counts match expected counts before a stage is marked done.
- the run can resume or force-rerun without mixing old and new outputs.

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
- timing by engine init, stage, chunk/prefetch, and postprocess
- representative failures
- OOM or context errors
- parameter changes recommended before full run

If performance is poor, classify the bottleneck before recommending changes:

- startup/relaunch
- shared filesystem or small-file cache
- media decode/preprocess
- model prefill/decode
- DP underfill from small write batch or chunk size
- vLLM capacity/OOM boundary
