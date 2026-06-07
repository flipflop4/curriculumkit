# spatial.map_from_traversal.v1

**Version:** 1.0.0
**Modality:** spatial
**Task:** classification
**Difficulty:** 0.6 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.map_from_traversal` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:map_from_traversal` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[6, 31]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.4 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** spatial.map_from_traversal.allocentric_target

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["spatial.map_from_traversal.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
