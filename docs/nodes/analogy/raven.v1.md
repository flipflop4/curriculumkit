# analogy.raven.v1

**Version:** 1.0.0
**Modality:** analogy
**Task:** classification
**Difficulty:** 0.55 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.raven_analogy` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:raven_analogy` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[12, 12]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.55 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** analogy.raven.matrix_completion

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["analogy.raven.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
