# quantity.estimate_count.v1

**Version:** 1.0.0
**Modality:** quantity
**Task:** classification
**Difficulty:** 0.3 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.estimate_count` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:estimate_count` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[16]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.75 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** quantity.estimate.bucketed_count

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["quantity.estimate_count.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
