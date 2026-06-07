# quantity.ordinal_vs_cardinal.v1

**Version:** 1.0.0
**Modality:** quantity
**Task:** classification
**Difficulty:** 0.45 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.ordinal_vs_cardinal` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:ordinal_vs_cardinal` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[8, 8]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.5 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** quantity.ordinal_vs_cardinal.mode_routing

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["quantity.ordinal_vs_cardinal.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
