# causal.intervention.v1

**Version:** 1.0.0
**Modality:** causal
**Task:** classification
**Difficulty:** 0.6 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.causal_intervention` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:causal_intervention` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[4, 8]` |
| Dtype | `float32` |
| Range | `[-6, 6]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.55 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** causal.intervention.bucket

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["causal.intervention.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
