# symbolic.logic.boolean

**Version:** 1.0.0
**Modality:** symbolic
**Task:** classification
**Difficulty:** 0.25 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.boolean_logic` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:boolean_logic` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[7]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.9 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** symbolic.boolean.evaluation

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["symbolic.logic.boolean"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
