# quantity.compare_counts.v1

**Version:** 1.0.0
**Modality:** quantity
**Task:** classification
**Difficulty:** 0.25 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.compare_counts` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:compare_counts` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[2, 16]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.85 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** quantity.compare.binary_counts

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["quantity.compare_counts.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
