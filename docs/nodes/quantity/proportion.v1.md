# quantity.proportion.v1

**Version:** 1.0.0
**Modality:** quantity
**Task:** classification
**Difficulty:** 0.4 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.proportion` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:proportion` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[2, 16]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.6 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** quantity.proportion.part_whole_ratio

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["quantity.proportion.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
