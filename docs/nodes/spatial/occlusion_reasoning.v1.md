# spatial.occlusion_reasoning.v1

**Version:** 1.0.0
**Modality:** spatial
**Task:** classification
**Difficulty:** 0.55 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.occlusion_reasoning` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:occlusion_reasoning` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[8, 8, 3]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.7 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** spatial.occlusion_reasoning.line_of_sight

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["spatial.occlusion_reasoning.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
