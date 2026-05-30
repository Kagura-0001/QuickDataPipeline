# QuickDataPipeline

QuickDataPipeline is a collection of Trae/Codex-style skills for designing, piloting, and scaling EvalSwift++/vLLM data-labeling workflows.

## Included skills

- `labeling-workflow-designer`: designs multi-stage annotation workflows, prompts, schemas, dataset adapters, and EvalSwift++ runtime placeholders from a project `label.md` and input samples.
- `labeling-pilot-configurator`: converts a static workflow design into a reproducible small pilot by configuring model paths, vLLM/EvalSwift++ runtime values, environment files, and validation checks.
- `labeling-shard-runner`: scales a validated pilot to full data pools by generating shard manifests, resumable run scripts, merge scripts, and progress checks.

## Suggested usage order

1. Use `labeling-workflow-designer` to inspect the annotation project and generate the minimal workflow code/config/prompt assets.
2. Use `labeling-pilot-configurator` to bind real model/runtime values and validate a small pilot run.
3. Use `labeling-shard-runner` after the pilot succeeds to split the full candidate pool and run labeling jobs safely.

## Repository layout

```text
.
├── labeling-workflow-designer/
├── labeling-pilot-configurator/
└── labeling-shard-runner/
```

Each skill contains a `SKILL.md` entrypoint plus supporting references, agent configuration, and any vendored assets needed by that skill.
