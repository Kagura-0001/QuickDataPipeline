---
name: labeling-workflow-designer
description: Use when designing a multi-stage data annotation or labeling workflow with EvalSwift++ and vLLM, including stage decomposition, prompts, dataset inputs, output schemas, static runtime placeholders, and the standard project scaffold used by later pilot and shard skills.
---

# Labeling Workflow Designer

Use this skill to turn an annotation request in a concrete project directory into the minimal EvalSwift++ + vLLM workflow scaffold and workflow code needed for that task. The main job is to keep Codex grounded in the user's `label.md`, the actual `inputs/` data, and EvalSwift++ primitives while producing a standard project layout that later skills can fill and run.

This skill repository vendors EvalSwift++ at `vendor/EvalSwiftpp`. When designing a workflow, inspect that code first for current interfaces, examples, dataset plugins, and launch templates.

## Default Scope

- Design annotation workflows as EvalSwift++ workflows, not standalone scripts or generic serving jobs.
- Prefer EvalSwift++ `eval` when a stage needs a dataset plugin, parser, metric, cache, or post-processing. Use EvalSwift++ `infer` only for simple response generation.
- Backends are limited to `vllm` and `video_o3_vllm`.
- Own the standard annotation project scaffold: `project.toml`, `env/`, `runtime/`, `workflow/`, `inputs/`, `runs/`, `production/`, and `output/`.
- Generate the smallest useful project-local code/config/prompt set for the task. Do not force a fixed workflow DSL unless it helps.
- Do not generate full data sharding, part manifests, machine-level run scripts, or resume/merge logic; that belongs to `$labeling-shard-runner`.
- Work static-design first: finish the project-local workflow design and code before asking the user to finalize model and runtime choices. Unknown model/hardware values must remain configurable placeholders until confirmation.
- Create runtime placeholders only. Do not write unconfirmed model paths, GPU counts, TP/DP values, context lengths, or vLLM capacity as final values.

## Workflow

1. Locate the annotation project:
   - treat the user's working directory or named directory as the project root
   - read `label.md` if present
   - inspect `inputs/` or legacy `input/` if present
   - if either `label.md` or candidate inputs are missing, state the gap before designing code

2. Understand the task from real context:
   - summarize the labeling goal from `label.md` without forcing a template
   - inspect input file types and sample records
   - infer data modality, important fields, IDs, media paths, and output needs
   - note ambiguous requirements as open decisions

3. Inspect EvalSwift++:
   - vendored EvalSwift++ code under `vendor/EvalSwiftpp`, especially dataset plugins, registries, CLI arguments, and Makefile examples
   - existing prompts, pilot results, and known failure modes

4. Decompose stages only if useful:
   - use cheap coarse filtering before expensive detailed labeling when useful
   - use a verifier stage when labels are subjective, high cost, or safety-critical
   - prefer one clear stage when the task is simple

5. Create or normalize the standard scaffold:
   - `project.toml` at project root with environment identity and `runtime.config = "runtime/runtime.yaml"`
   - `inputs/sources/` for raw or copied source references
   - `inputs/parts/` reserved for `$labeling-shard-runner`
   - `workflow/` for prompts, configs, schemas, plugins, parsers, and stage code
   - `runtime/runtime.yaml` as the single user-edited runtime placeholder
   - `runtime/export_runtime_env.py` placeholder or helper when useful
   - `env/setup_env.sh` and `env/activate_env.sh` placeholders that use `~/.venv/<project>-evalswiftpp`
   - `runs/pilot/`, `production/`, and `output/` directories as stable targets for later skills

6. Define model requirements, not final model choices:
   - record per-stage model capability requirements, such as text/image/video support and expected context
   - record required `model_type`, `use_hf`, LoRA/adapters, and multimodal requirements as placeholders unless confirmed
   - if the user already provided a concrete local model, inspect local config only to inform placeholders and risks

7. Design prompts:
   - write stage-specific prompts with exact output requirements
   - prefer structured JSON outputs for machine parsing
   - include uncertainty and abstention policy when labels are ambiguous

8. Map each stage to EvalSwift++:
   - choose `evalswiftpp eval` or `evalswiftpp infer`
   - choose or define `dataset_pp`
   - define how `BaseDatasetPP.build_dataset` should turn input rows into `messages`, media fields, labels, and `pp_meta`
   - define whether an answer parser or metric hook is needed
   - define `result_path` and required JSONL columns

9. Record runtime pressure points, but do not tune runtime here:
   - identify which stages are likely CPU/IO bound, media-decode heavy, vision-encoder heavy, long-prefill heavy, or decode heavy
   - record the parameter groups that must be validated later: TP/derived DP, `max_num_seqs`, `max_num_batched_tokens`, `write_batch_size`, chunk size, image/video token budgets, media decode policy, and cache location
   - require pilot-time timing for engine init, each stage, chunk/prefetch, postprocess, output counts, and parse success
   - if the user has not provided model path or hardware resources, use config placeholders rather than hard-coded fake defaults
   - leave final capacity values to `$labeling-pilot-configurator`; hand runtime failures to `$labeling-runtime-diagnoser`

10. Generate project-local workflow code:
   - prompts, config, dataset adapter/plugin, parser, schema, or run script as needed by the task
   - keep code outside `vendor/EvalSwiftpp` by default
   - set `PYTHONPATH` or plugin loading so project-local code can use vendored EvalSwift++
   - include only a placeholder pilot command or minimal entrypoint if useful
   - leave concrete runtime values, model-specific inference settings, environment installation, and pilot execution to `$labeling-pilot-configurator`

11. Enter the model/runtime confirmation checkpoint:
   - what was inferred from `label.md` and `inputs/`
   - how the code uses EvalSwift++
   - scaffold status and key files created
   - runtime parameter placeholders and assumptions
   - model/runtime requirement table per stage with user-provided values, placeholders, and recommended starting points
   - open decisions before full-scale labeling

After user confirmation, `$labeling-pilot-configurator` should fill confirmed runtime values in `runtime/runtime.yaml`, perform model inference research, install or validate the environment, and run a pilot. Existing projects may still use `runtime/runtime_pilot.yaml`; new scaffolds should prefer `runtime/runtime.yaml`. Do not treat unconfirmed model names, GPU counts, TP, DP, or context lengths as final.

Hand off to `$labeling-pilot-configurator` after static workflow code is generated and the user is ready to configure real model/runtime values and validate a pilot.

## Reference Files

- Read `references/evalswiftpp_workflow.md` when mapping stages to EvalSwift++ plugin/config concepts.
- Read `references/evalswiftpp_vllm.md` when setting EvalSwift++ and vLLM parameters.
- Read `references/prompt_schema.md` when writing stage prompts and JSON output schemas.
- Read `references/stage_profiles.md` for starting-point parameter values by modality.
- Read `references/project_context.md` when working inside an annotation project directory.
- Read `references/runtime_confirmation.md` before writing runtime placeholders or confirmation tables.
- Read `references/workflow_schema.md` only when a structured YAML workflow is useful.
- Inspect `vendor/EvalSwiftpp` when exact implementation details matter.

## Required Response Shape

When presenting or finishing work, include:

- concise summary of `label.md` and sampled `inputs/` or documented legacy input path
- scaffold files created and any legacy input paths normalized
- generated files and their roles
- EvalSwift++ entrypoint and plugin/config path
- model/runtime requirement table with placeholders and recommended values
- open decisions that need user confirmation
- most important runtime pressure point for each stage

Avoid pretending that capacity values are exact. Mark them as starting points until validated by a pilot run.
