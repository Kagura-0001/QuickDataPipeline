# Sharding Rules

## Manifest

Use JSONL for easy append/filter:

```json
{"shard_id":"0000","input":"shards/input_0000.jsonl","output":"outputs/full/shard_0000.jsonl","log":"logs/shard_0000.log","expected_count":12500,"machine":"node_a","status":"pending"}
```

## Count-Balanced Sharding

Default for homogeneous text/image rows:

- count total rows
- split into contiguous or round-robin shards
- preserve stable ordering unless randomization is requested

## Weighted Sharding

Use when records have high variance:

- video duration
- file size
- frame count
- estimated prompt tokens
- prior-stage cost estimate

Prefer greedy bin packing by weight when weights are available.

## Output Safety

- completed shard: output exists and record count matches expected count
- failed shard: missing output, parse failures above threshold, or count mismatch
- resume should run only failed/missing shards by default
