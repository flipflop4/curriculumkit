# quantity.magnitude_estimation.v1

**Version:** 1.0.0
**Modality:** quantity
**Task:** classification
**Difficulty:** 0.4 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.magnitude_estimation` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:magnitude_estimation` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[32]` |
| Dtype | `float32` |
| Range | `[-0.3, 1.3]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.5 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** quantity.magnitude.order_of_magnitude

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["quantity.magnitude_estimation.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
