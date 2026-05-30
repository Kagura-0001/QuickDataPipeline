# Run Script Behavior

Generated scripts should be boring and resumable.

## run_shard.sh

Inputs:

- `SHARD_ID`
- shard manifest path
- runtime env/config from pilot

Behavior:

- load shard metadata
- skip successful output unless `FORCE=1`
- source the named venv from pilot config
- export `PYTHONPATH`
- run EvalSwift++ on the shard input
- write per-shard log

## run_all_local.sh

- run all shards sequentially or with bounded local parallelism
- default parallelism should be conservative
- support `MAX_JOBS`

## run_all_ssh.sh

Only generate when hostnames are available and shared filesystem assumptions are clear.

## merge_outputs.sh

- merge shard outputs in shard id order
- validate total count
- write a summary
- do not delete shard outputs

## check_progress.py

Report:

- total shards
- completed shards
- failed/missing shards
- expected vs actual rows
- parse success if checker exists
