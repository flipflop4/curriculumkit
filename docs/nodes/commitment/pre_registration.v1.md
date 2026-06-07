# commitment.pre_registration.v1

**Version:** 1.0.0
**Modality:** commitment
**Task:** classification
**Difficulty:** 0.6 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.pre_registration` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:pre_registration` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[2, 8]` |
| Dtype | `float32` |
| Range | `[-1, 2]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| pre_registration_score | 0.55 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** commitment.pre_registration.commit_then_evaluate

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["commitment.pre_registration.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
