# quantity.subitizing.v1

**Version:** 1.0.0
**Modality:** quantity
**Task:** classification
**Difficulty:** 0.3 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.subitizing` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:subitizing` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[8, 8]` |
| Dtype | `float32` |
| Range | `[-0.3, 1.3]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.6 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** quantity.subitize.small_count

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["quantity.subitizing.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
