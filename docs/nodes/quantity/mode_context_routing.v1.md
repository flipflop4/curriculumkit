# quantity.mode_context_routing.v1

**Version:** 1.0.0
**Modality:** quantity
**Task:** classification
**Difficulty:** 0.2 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.mode_context_routing` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:mode_context_routing` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[8, 8]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.95 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** quantity.mode_context.routing

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["quantity.mode_context_routing.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
