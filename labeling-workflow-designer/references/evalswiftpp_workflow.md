# Designing Workflows With EvalSwift++

This skill should design around EvalSwift++ primitives, not generic scripts.

## EvalSwift++ Concepts to Use

- `evalswiftpp eval`: preferred for annotation stages that need dataset plugins, caching, answer parsing, metrics, or post-processing.
- `evalswiftpp infer`: acceptable for simple one-pass response generation over an existing `val_dataset`.
- `dataset_pp`: the stage-level dataset plugin name.
- `BaseDatasetPP`: expected abstraction for turning source records into EvalSwift++ inference rows and computing stage-specific metrics or summaries.
- `ANSWER_PARSER_REGISTRY`: use when raw model text must be parsed into structured labels.
- `pp_meta`: preserve source IDs, paths, timestamps, prior-stage outputs, and review metadata through inference.

## Stage Design Checklist

For each stage, specify:

```yaml
evalswiftpp:
  entrypoint: eval
  dataset_pp: stage_plugin_name
  use_evalswiftpp_cache: true
  val_dataset: null
  result_path: outputs/<workflow>/<stage>/results.jsonl
```

Then define the dataset adapter contract:

```yaml
dataset_adapter_spec:
  needed: true
  source_format: jsonl
  input_rows:
    sample_id: required
    text: optional
    image_path: optional
    video_path: optional
    prior_stage_output: optional
  output_dataset_columns:
    - messages
    - images
    - videos
    - audios
    - label
    - pp_meta
  pp_meta:
    - sample_id
    - source_path
    - stage_id
```

## EvalSwift++ Row Contract

A stage dataset should usually emit records compatible with `InferRequest`:

```yaml
messages:
  - role: user
    content: rendered prompt with sample fields
images: optional list
videos: optional list
audios: optional list
label: optional gold or expected field
pp_meta:
  sample_id: original ID
  source: original row metadata
  workflow_stage: stage id
```

EvalSwift++ writes results with fields such as:

```yaml
response: raw model response
labels: removed label or reference
logprobs: optional
messages: prompt plus assistant response
pp_meta: preserved metadata
```

Design output schemas around parsed `response`, but keep the raw response available for audit.

## When to Create a Dataset Plugin

Create or request a plugin when:

- source rows are not already a supported `val_dataset`
- prompts must be rendered from custom fields
- media paths need preprocessing
- prior-stage outputs feed into the next prompt
- metrics or structured parse summaries are required

Do not create a plugin only to change vLLM runtime parameters; that belongs in the stage config.

## Multi-Stage Data Flow

Represent stage dependencies explicitly:

```yaml
stages:
  - stage_id: s1_filter
    depends_on: []
  - stage_id: s2_detail
    depends_on: [s1_filter]
```

For downstream stages, specify how prior outputs are selected and transformed:

```yaml
input:
  source_stage: s1_filter
  selection:
    include_if: response.label in ["keep", "unsure"]
  row_to_evalswiftpp:
    pp_meta: carry sample_id, s1 label, s1 confidence
```

## Output Quality Plan

For every workflow, include:

- pilot size
- parse success target
- manual review sample policy
- expected label distribution checks
- failure modes and remediation
