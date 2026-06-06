# resource.budget_aware_classification.v1

**Version:** 1.0.0
**Modality:** resource
**Task:** classification
**Difficulty:** 0.5 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.budget_aware_classification` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:budget_aware_classification` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[19]` |
| Dtype | `float32` |
| Range | `[-3, 4]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy_in_valid_set | 0.6 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** resource.budget_aware.tolerant_accuracy

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["resource.budget_aware_classification.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
