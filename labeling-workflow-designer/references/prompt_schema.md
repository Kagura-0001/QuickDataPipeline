# Prompt and Output Schema Guidance

## Prompt Requirements

Each stage prompt should include:

- role and task definition
- input fields the model may use
- exact output JSON schema
- label definitions
- ambiguity policy
- failure/abstention behavior
- examples only if they reduce ambiguity

Prefer deterministic labeling:

```yaml
temperature: 0
```

## JSON Output Pattern

Use a single JSON object unless the stage naturally emits multiple items.

```json
{
  "label": "keep|drop|unsure",
  "confidence": 0.0,
  "reason": "short evidence-based explanation"
}
```

For extraction:

```json
{
  "items": [
    {
      "span": "string",
      "label": "string",
      "evidence": "string",
      "confidence": 0.0
    }
  ],
  "status": "ok|no_evidence|ambiguous"
}
```

For video grounding:

```json
{
  "label": "yes|no|unsure",
  "timestamps": [
    {
      "start_sec": 0.0,
      "end_sec": 0.0,
      "evidence": "string"
    }
  ],
  "confidence": 0.0,
  "reason": "string"
}
```

## Schema Rules

- Include `sample_id` in every output if available.
- Include the stage id in metadata when practical.
- Use enums for labels.
- Include `confidence` only if the downstream process uses it.
- Do not require long free-form rationales unless needed for review.
