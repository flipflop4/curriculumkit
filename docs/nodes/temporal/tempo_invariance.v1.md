# temporal.tempo_invariance.v1

**Version:** 1.0.0
**Modality:** temporal
**Task:** classification
**Difficulty:** 0.5 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.tempo_invariance` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:tempo_invariance` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[32]` |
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
**Grants:** temporal.tempo_invariance.pattern_id

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["temporal.tempo_invariance.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
