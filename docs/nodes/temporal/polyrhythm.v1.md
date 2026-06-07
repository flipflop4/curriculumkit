# temporal.polyrhythm.v1

**Version:** 1.0.0
**Modality:** temporal
**Task:** classification
**Difficulty:** 0.5 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.polyrhythm` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:polyrhythm` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[4, 32]` |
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
**Grants:** temporal.polyrhythm.alignment_detection

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["temporal.polyrhythm.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
