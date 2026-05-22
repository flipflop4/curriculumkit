# tooluse.calculator.v1

**Version:** 1.0.0
**Modality:** tooluse
**Task:** tool_use
**Difficulty:** 0.3 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `tool.calculator` |
| License | CC0-1.0 |
| Source | [github.com/flipflop4/curriculumkit](https://github.com/flipflop4/curriculumkit) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[16]` |
| Dtype | `int64` |
| Range | `[0, 64]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.6 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** tooluse.calculator

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["tooluse.calculator.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
