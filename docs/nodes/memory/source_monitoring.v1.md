# memory.source_monitoring.v1

**Version:** 1.0.0
**Modality:** memory
**Task:** interactive
**Difficulty:** 0.55 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `_stub.environment` |
| License | Apache-2.0 (curriculumkit environment probe) |
| Source | `urn:curriculumkit:probe:source_monitoring` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[128]` |
| Dtype | `uint8` |
| Range | `[0, 255]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| source_discrimination_auc | 0.6 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** (none)

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["memory.source_monitoring.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
