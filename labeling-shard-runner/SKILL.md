---
name: labeling-shard-runner
description: Use after an EvalSwift++ labeling pilot succeeds, when splitting large candidate pools into inputs/parts, generating production run scripts, per-part run directories, merge scripts, resume logic, and progress checks.
---

# Labeling Shard Runner

Use this skill after `$labeling-pilot-configurator` has produced a working pilot. The goal is to scale a validated EvalSwift++ workflow to the full candidate pool safely and resumably.

If no successful pilot result exists, stop and hand back to `$labeling-pilot-configurator`.

## Scope

- Split candidate data into shards.
- Map shards to available machines or local jobs.
- Generate one-click run scripts, merge scripts, resume scripts, and progress checks.
- Reuse pilot-confirmed model and runtime parameters.
- Reuse the pilot's single runtime config; do not fork model/vLLM settings into separate shard env files.
- Use the existing standard scaffold; do not create or modify `project.toml`, `env/`, or model/runtime values except for read-only validation.
- Do not redesign prompts or task semantics unless the pilot revealed a blocking issue.
- Freeze the validated runtime before launching production shards.

## Default Strategy

For annotation workloads, prefer independent data shards over multi-node torchrun:

- each shard is a separate job
- each job uses local GPUs with EvalSwift++ DP/TP
- failures are isolated to shard outputs
- reruns skip completed shards by default

Only use multi-node torchrun when the user explicitly asks or the model cannot fit on one machine.

## Workflow

1. Read validated project state:
   - `label.md`
   - workflow code
   - pilot runtime config, normally `runtime/runtime.yaml`
   - successful pilot output
   - successful pilot timing and runtime metadata
   - input pool path and schema
   - standard scaffold paths from `project.toml`

2. Read machine resources:
   - user-provided `machines.yaml`, host list, or current machine
   - GPU count and memory when available
   - working directories and shared filesystem assumptions

3. Plan shards:
   - choose shard count
   - default to record-count balanced shards
   - use weighted sharding when records vary greatly by duration, frame count, file size, or estimated token count
   - write a part manifest with part id, input path, run directory, output path, expected count, assigned machine, and status

4. Generate run assets:
   - `inputs/parts/`
   - `inputs/parts/manifest.jsonl`
   - `production/prepare_parts.py` or `production/prepare_parts.sh`
   - `production/run_part.sh` or a resource-specific wrapper such as `production/run_part_32gpu.sh`
   - `production/run_all_local.sh` if local batch execution is useful
   - `production/run_all_ssh.sh` only if hosts and shared filesystem assumptions are clear
   - `production/resume_failed.sh`
   - `production/merge_outputs.sh`
   - `production/check_progress.py`
   - per-part directories under `runs/<part_id>/`

5. Preserve safety:
   - production launchers must read the same runtime source of truth as the successful pilot
   - print or write the resolved model path, TP, derived local/global DP, `max_num_seqs`, `max_num_batched_tokens`, write batch/chunk sizes, cache mode, image/video token limits, and expected row counts
   - warn when per-stage write batch or chunk size is smaller than global DP
   - keep high-frequency intermediate caches on local storage or in memory; shared filesystems are for source inputs, logs, and final outputs
   - require persistent engine mode when the pilot needed it for acceptable startup/runtime behavior
   - never overwrite existing successful part outputs unless explicitly requested
   - write logs per part
   - make commands resumable
   - make merge deterministic
   - validate expected counts before and after merge

## Resource Rules

- Machine means any execution resource: a single host, multi-GPU host, container, or scheduler allocation.
- A machine may have unknown GPU count. If unknown, generate detection code or require `GPU_COUNT`.
- Per-machine jobs should use the pilot-confirmed runtime config and export helper, adjusted only for part input/output and launcher-provided parallelism.
- Accept platform-injected `NPROC_PER_NODE`, `NNODES`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT`; map Arnold-style variables when present instead of asking the user to export them manually.
- Treat `nproc_per_node` and `nnodes` in the pilot runtime YAML as local fallback values. Launcher-provided environment values override them.
- For each job, compute or document `DP = NPROC_PER_NODE * NNODES / TP`.
- Before giving a production command, include the expected local/global DP and the minimum records needed per batch/chunk to feed those DP groups.

## Reference Files

- Read `references/machines.md` for machine resource schema.
- Read `references/sharding.md` for shard manifest and balancing rules.
- Read `references/run_scripts.md` for script behavior.

## Completion Output

Report:

- input pool and record count
- part count and assignment strategy
- generated run/merge/resume/check files
- exact one-click command
- assumptions about shared filesystem or SSH
- remaining risks before full run
