# temporal.periodicity_detection.v1

**Version:** 1.0.0
**Modality:** temporal
**Task:** classification
**Difficulty:** 0.4 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.periodicity_detection` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:periodicity_detection` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[64]` |
| Dtype | `float32` |
| Range | `[-1, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.7 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** temporal.periodicity.discrimination

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["temporal.periodicity_detection.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
