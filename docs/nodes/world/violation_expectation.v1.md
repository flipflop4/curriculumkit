# world.violation_expectation.v1

**Version:** 1.0.0
**Modality:** vision
**Task:** interactive
**Difficulty:** 0.5 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `_stub.environment` |
| License | Apache-2.0 (curriculumkit environment probe) |
| Source | `urn:curriculumkit:probe:violation_expectation` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[8, 1, 16, 16]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| voe_separation | 0.05 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** (none)

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["world.violation_expectation.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
