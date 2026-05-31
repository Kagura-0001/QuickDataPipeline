# Run Script Behavior

Generated scripts should be boring and resumable.

## production/run_part.sh

Inputs:

- `PART_ID`
- part manifest path, default `inputs/parts/manifest.jsonl`
- single runtime config from pilot, normally `runtime/runtime.yaml`

Behavior:

- load part metadata
- skip successful output unless `FORCE=1`
- source the named venv from pilot config
- load runtime through the same export helper used by pilot
- preserve launcher/platform variables such as `NPROC_PER_NODE`; map Arnold variables when present
- let launcher environment override YAML fallback values for `nproc_per_node` and `nnodes`
- export `PYTHONPATH`
- run EvalSwift++ on the part input
- write logs under `runs/<part_id>/logs/`
- write final output under `runs/<part_id>/final.jsonl`
- write or update `runs/<part_id>/state.json` so interruption and resume are inspectable

## production/run_all_local.sh

- run all parts sequentially or with bounded local parallelism
- default parallelism should be conservative
- support `MAX_JOBS`

## production/run_all_ssh.sh

Only generate when hostnames are available and shared filesystem assumptions are clear.

## production/resume_failed.sh

- inspect `inputs/parts/manifest.jsonl` and `runs/<part_id>/state.json`
- rerun only missing, failed, or incomplete parts by default
- allow `FORCE=1` for explicit reruns

## production/merge_outputs.sh

- merge part outputs in manifest order
- validate total count
- write a summary
- write merged output under `output/`
- do not delete part outputs

## production/check_progress.py

Report:

- total parts
- completed parts
- failed/missing parts
- expected vs actual rows
- parse success if checker exists
