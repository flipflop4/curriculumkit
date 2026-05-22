# symbolic.arithmetic.basic

**Version:** 1.0.0
**Modality:** symbolic
**Task:** classification
**Difficulty:** 0.3 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.arithmetic` |
| License | CC0-1.0 |
| Source | [github.com/flipflop4/curriculumkit](https://github.com/flipflop4/curriculumkit) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[3]` |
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
**Grants:** symbolic.arithmetic.addsub

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["symbolic.arithmetic.basic"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
