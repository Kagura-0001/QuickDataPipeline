---
name: labeling-workflow-designer
description: Use when designing a multi-stage data annotation or labeling workflow with EvalSwift++ and vLLM, including stage decomposition, model choices, prompts, dataset inputs, output schemas, and per-stage runtime config.
---

# Labeling Workflow Designer

Use this skill to turn an annotation request in a concrete project directory into the minimal EvalSwift++ + vLLM workflow code needed for that task. The main job is to keep Codex grounded in the user's `label.md`, the actual `input/` data, and EvalSwift++ primitives while leaving implementation details flexible.

This skill repository vendors EvalSwift++ at `vendor/EvalSwiftpp`. When designing a workflow, inspect that code first for current interfaces, examples, dataset plugins, and launch templates.

## Default Scope

- Design annotation workflows as EvalSwift++ workflows, not standalone scripts or generic serving jobs.
- Prefer EvalSwift++ `eval` when a stage needs a dataset plugin, parser, metric, cache, or post-processing. Use EvalSwift++ `infer` only for simple response generation.
- Backends are limited to `vllm` and `video_o3_vllm`.
- Generate the smallest useful project-local code/config/prompt set for the task. Do not force a fixed workflow DSL unless it helps.
- Do not generate full data sharding or machine-level run scripts; that belongs to a runner/planner skill. A small pilot run entrypoint is in scope.
- Work static-design first: finish the project-local workflow design and code before asking the user to finalize model and runtime choices. Unknown model/hardware values must remain configurable placeholders until confirmation.

## Workflow

1. Locate the annotation project:
   - treat the user's working directory or named directory as the project root
   - read `label.md` if present
   - inspect `input/` if present
   - if either `label.md` or `input/` is missing, state the gap before designing code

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

5. Choose models:
   - choose a model per stage, not only globally
   - record required `model_type`, `use_hf`, LoRA/adapters, and multimodal requirements
   - if model config is local, inspect it before setting context and vLLM capacity

6. Design prompts:
   - write stage-specific prompts with exact output requirements
   - prefer structured JSON outputs for machine parsing
   - include uncertainty and abstention policy when labels are ambiguous

7. Map each stage to EvalSwift++:
   - choose `evalswiftpp eval` or `evalswiftpp infer`
   - choose or define `dataset_pp`
   - define how `BaseDatasetPP.build_dataset` should turn input rows into `messages`, media fields, labels, and `pp_meta`
   - define whether an answer parser or metric hook is needed
   - define `result_path` and required JSONL columns

8. Configure runtime groups together:
   - parallelism: `NPROC_PER_NODE`, `NNODES`, `tp`, derived `dp`
   - capacity: `max_model_len`, `gpu_memory_utilization`, `max_num_seqs`, `max_num_batched_tokens`, `write_batch_size`
   - multimodal: `limit_mm_per_prompt`, `mm_processor_cache_gb`, video frame policy
   - generation: `temperature`, `max_new_tokens`, parser constraints
   - if the user has not provided model path or hardware resources, use environment variables or config placeholders rather than hard-coded fake defaults

9. Generate project-local workflow code:
   - prompts, config, dataset adapter/plugin, parser, schema, or run script as needed by the task
   - keep code outside `vendor/EvalSwiftpp` by default
   - set `PYTHONPATH` or plugin loading so project-local code can use vendored EvalSwift++
   - include a pilot run command or script for a small sample
   - make runnable scripts require critical unknowns with shell checks, for example `: "${MODEL:?set MODEL}"` and `: "${NPROC_PER_NODE:?set NPROC_PER_NODE}"`

10. Enter the model/runtime confirmation checkpoint:
   - what was inferred from `label.md` and `input/`
   - how the code uses EvalSwift++
   - runtime parameter choices and assumptions
   - model/runtime table per stage with user-provided values, placeholders, and recommended starting values
   - open decisions before full-scale labeling

After user confirmation, update the generated config or env file with the confirmed values. Do not treat unconfirmed model names, GPU counts, TP, DP, or context lengths as final.

Hand off to `$labeling-pilot-configurator` after static workflow code is generated and the user is ready to configure real model/runtime values and validate a pilot.

## Reference Files

- Read `references/evalswiftpp_workflow.md` when mapping stages to EvalSwift++ plugin/config concepts.
- Read `references/evalswiftpp_vllm.md` when setting EvalSwift++ and vLLM parameters.
- Read `references/prompt_schema.md` when writing stage prompts and JSON output schemas.
- Read `references/stage_profiles.md` for starting-point parameter values by modality.
- Read `references/project_context.md` when working inside an annotation project directory.
- Read `references/workflow_schema.md` only when a structured YAML workflow is useful.
- Inspect `vendor/EvalSwiftpp` when exact implementation details matter.

## Required Response Shape

When presenting or finishing work, include:

- concise summary of `label.md` and sampled `input/`
- generated files and their roles
- EvalSwift++ entrypoint and plugin/config path
- model/runtime confirmation table with placeholders and recommended values
- open decisions that need user confirmation
- most important runtime parameter group for each stage

Avoid pretending that capacity values are exact. Mark them as starting points until validated by a pilot run.
