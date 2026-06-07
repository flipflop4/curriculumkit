# spatial.frame_translation.v1

**Version:** 1.0.0
**Modality:** spatial
**Task:** classification
**Difficulty:** 0.55 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.frame_translation` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:frame_translation` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[8, 25]` |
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
**Grants:** spatial.frame_translation.ego_to_allo

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["spatial.frame_translation.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
