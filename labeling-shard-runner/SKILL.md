---
name: labeling-shard-runner
description: Use after an EvalSwift++ labeling pilot succeeds, when splitting large candidate pools across machines, generating shard manifests, one-click run scripts, merge scripts, resume logic, and progress checks.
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
- Do not redesign prompts or task semantics unless the pilot revealed a blocking issue.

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
   - pilot runtime config, normally `runtime/runtime_pilot.yaml`
   - successful pilot output
   - input pool path and schema

2. Read machine resources:
   - user-provided `machines.yaml`, host list, or current machine
   - GPU count and memory when available
   - working directories and shared filesystem assumptions

3. Plan shards:
   - choose shard count
   - default to record-count balanced shards
   - use weighted sharding when records vary greatly by duration, frame count, file size, or estimated token count
   - write a manifest with shard id, input path, output path, expected count, assigned machine, and status

4. Generate run assets:
   - `shards/`
   - `shards/manifest.jsonl`
   - `runs/run_shard.sh`
   - `runs/run_all_local.sh`
   - `runs/run_all_ssh.sh` if hosts are provided
   - `runs/resume_failed.sh`
   - `runs/merge_outputs.sh`
   - `runs/check_progress.py`

5. Preserve safety:
   - never overwrite existing successful shard outputs unless explicitly requested
   - write logs per shard
   - make commands resumable
   - make merge deterministic
   - validate expected counts before and after merge

## Resource Rules

- Machine means any execution resource: a single host, multi-GPU host, container, or scheduler allocation.
- A machine may have unknown GPU count. If unknown, generate detection code or require `GPU_COUNT`.
- Per-machine jobs should use the pilot-confirmed runtime config and export helper, adjusted only for shard input/output and launcher-provided parallelism.
- Accept platform-injected `NPROC_PER_NODE`, `NNODES`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT`; map Arnold-style variables when present instead of asking the user to export them manually.
- For each job, compute or document `DP = NPROC_PER_NODE * NNODES / TP`.

## Reference Files

- Read `references/machines.md` for machine resource schema.
- Read `references/sharding.md` for shard manifest and balancing rules.
- Read `references/run_scripts.md` for script behavior.

## Completion Output

Report:

- input pool and record count
- shard count and assignment strategy
- generated run/merge/resume/check files
- exact one-click command
- assumptions about shared filesystem or SSH
- remaining risks before full run
