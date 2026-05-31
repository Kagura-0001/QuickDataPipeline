# Part Sharding Rules

## Manifest

Use JSONL for easy append/filter:

```json
{"part_id":"part_00000","input":"inputs/parts/part_00000.jsonl","run_dir":"runs/part_00000","output":"runs/part_00000/final.jsonl","log":"runs/part_00000/logs/run.log","expected_count":20000,"machine":"node_a","status":"pending"}
```

Write the manifest at `inputs/parts/manifest.jsonl`. Store part data files beside it under `inputs/parts/`.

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

- completed part: output exists and record count matches expected count
- failed part: missing output, parse failures above threshold, or count mismatch
- resume should run only failed/missing parts by default
- merge should read part outputs in manifest order and never delete per-part outputs
