# resource.budget_request.v1

**Version:** 1.0.0
**Modality:** resource
**Task:** classification
**Difficulty:** 0.6 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.budget_request` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:budget_request` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[11]` |
| Dtype | `float32` |
| Range | `[-3, 4]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| budget_request_score | 0.45 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** resource.budget_request.confidence_calibration

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["resource.budget_request.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
