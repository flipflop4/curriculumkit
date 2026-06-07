# resource.graceful_degradation.v1

**Version:** 1.0.0
**Modality:** resource
**Task:** classification
**Difficulty:** 0.55 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.graceful_degradation` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:graceful_degradation` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[19]` |
| Dtype | `float32` |
| Range | `[-3, 4]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| graceful_degradation_score | 0.7 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** resource.graceful_degradation.smooth_floor

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["resource.graceful_degradation.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
