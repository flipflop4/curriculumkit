# recovery.self_correction.v1

**Version:** 1.0.0
**Modality:** recovery
**Task:** classification
**Difficulty:** 0.6 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.self_correction` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:self_correction` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[3, 8]` |
| Dtype | `float32` |
| Range | `[-1, 2]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| self_correction_score | 0.45 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** recovery.self_correction.marker_then_answer_flip

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["recovery.self_correction.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
