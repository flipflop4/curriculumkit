# tooluse.shell.v1

**Version:** 1.0.0
**Modality:** tooluse
**Task:** tool_use
**Difficulty:** 0.4 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `tool.shell` |
| License | CC0-1.0 |
| Source | [github.com/flipflop4/curriculumkit](https://github.com/flipflop4/curriculumkit) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[32]` |
| Dtype | `int64` |
| Range | `[0, 64]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| tool_use_reward | 0.6 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** tooluse.shell

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["tooluse.shell.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
