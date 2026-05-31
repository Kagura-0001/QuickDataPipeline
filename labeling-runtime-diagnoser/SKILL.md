---
name: labeling-runtime-diagnoser
description: Use when an EvalSwift++/vLLM labeling pilot or production shard is slow, OOMs, stalls, underutilizes GPUs, has suspicious DP/TP behavior, or shows cache/media IO bottlenecks.
---

# Labeling Runtime Diagnoser

Use this skill after a labeling workflow has a runnable EvalSwift++/vLLM command and runtime evidence exists or can be collected. The goal is to diagnose runtime behavior and propose the smallest next experiment, not to redesign prompts or label semantics.

## Scope

- Diagnose vLLM/EvalSwift++ runtime failures and performance issues.
- Interpret OOM, NCCL/torchrun stalls, GPU utilization gaps, slow stages, cache/IO waits, media decode bottlenecks, and DP/TP underfill.
- Produce concrete commands for the next measurement or rerun.
- Patch runtime configs or launch scripts only when the evidence points to a narrow fix.

## Workflow

1. Collect evidence:
   - current command or launcher script
   - `run.env` or resolved runtime exports
   - `timing.json` or stage timing logs
   - pipeline logs around engine init, vLLM args, stage start/end, progress bars, errors, and completion markers
   - relevant `nvidia-smi`, `pmon`, OOM, NCCL, and process/rank mapping output

2. Establish runtime shape:
   - model path/type and backend
   - `world_size`, TP, derived local/global DP
   - `max_num_seqs`, `max_num_batched_tokens`, max model length, GPU memory utilization
   - write batch/chunk sizes and expected rows per stage
   - image/video count and token budgets
   - cache mode, cache location, media decoder, and prefetch workers

3. Classify the bottleneck before changing config:
   - repeated engine startup or relaunch
   - shared filesystem/small-file cache
   - media decode/preprocess
   - DP underfill from too-small write batch or chunk size
   - vLLM capacity/OOM boundary
   - model prefill/decode dominance
   - distributed launch/NCCL/rank issue

4. Diagnose with a narrow runbook:
   - read `references/runtime_diagnosis.md` for commands and decision rules
   - do not infer GPU health from a single `nvidia-smi` snapshot; request or run `pmon` when possible
   - map PIDs to rank/env before claiming a rank or GPU is idle
   - distinguish `write_batch_size` from vLLM concurrency and token scheduling

5. Recommend one next experiment:
   - give an exact rerun command
   - state the expected observation
   - state the stop condition, such as OOM, no throughput gain, parse failure, or unchanged stage timing
   - preserve the last known-good config unless the user asks to replace it

## Response Shape

Report:

- likely bottleneck and confidence
- evidence used, with file paths or commands
- resolved TP/DP and key vLLM/media/cache parameters
- one or two minimal changes to test
- exact command and monitoring command
- what logs or metrics decide the next step

If evidence is missing, ask for the smallest missing artifact or give the command to collect it.

## Reference Files

- Read `references/runtime_diagnosis.md` for the diagnostic command set and decision tree.
