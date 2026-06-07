# temporal.boundary_detection.v1

**Version:** 1.0.0
**Modality:** temporal
**Task:** classification
**Difficulty:** 0.5 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.boundary_detection` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:boundary_detection` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[2, 32]` |
| Dtype | `float32` |
| Range | `[-0.5, 1.5]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.4 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** temporal.boundary_detection.next_boundary

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["temporal.boundary_detection.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
