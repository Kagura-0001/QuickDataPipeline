# Model Inference Research

After the user confirms a model path or HF id, perform current web research before writing final runtime values. This step is required because model-specific inference controls change often and directly affect label quality.

## Sources

Use primary sources first:

- official model card or repository for the exact model family/version
- local model `config.json`, `generation_config.json`, tokenizer config, processor config, and chat template files
- official vLLM documentation and release notes for the installed or target vLLM version
- official Transformers/SWIFT/EvalSwift++ documentation or source for CLI args and template behavior
- vendor issue notes only when primary docs are silent and the issue matches the exact model/runtime failure

Do not rely on memory for model-specific behavior that may have changed. If the user forbids network access, inspect local model files and installed package source, then mark web confirmation as missing.

## Required Findings

Record whether each field is confirmed, unsupported, or unresolved:

- model identity: local path, HF id, architecture, model type alias expected by the stack
- chat template: template name/backend, required system prompt behavior, multimodal message format
- thinking/reasoning: `enable_thinking`, `preserve_thinking`, non-thinking prefixes, reasoning tags, and whether output can include hidden or visible thoughts
- structured output: JSON mode, schema/regex constraints, stop words, response prefix, parser strategy, and code-fence handling
- generation: temperature, top-p/top-k, repetition penalty, max new tokens per stage, and stop conditions
- context and media limits: max context, image/video count limits, processor cache, and media processor kwargs
- vLLM compatibility: minimum version, tensor parallel constraints, dtype, attention/kernel notes, and known unsupported features
- environment/runtime libraries: CUDA/NVIDIA compat requirements, driver library ordering, and package pins

## Project Note

Create or update `runtime/model_inference_research.md` in the annotation project:

```markdown
# Model Inference Research

- model: ...
- runtime stack: EvalSwift++ ..., SWIFT ..., vLLM ..., Transformers ...
- date checked: ...

## Sources

- ...

## Confirmed Runtime Fields

| Concern | Confirmed value | Applied in | Source |
| --- | --- | --- | --- |
| thinking mode | ... | `runtime/runtime.yaml` | ... |

## Unresolved / Guarded

- ...
```

Validation should treat missing research notes, uncited model-specific assumptions, or un-applied confirmed fields as pilot configuration gaps.
