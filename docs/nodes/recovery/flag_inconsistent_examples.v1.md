# recovery.flag_inconsistent_examples.v1

**Version:** 1.0.0
**Modality:** recovery
**Task:** classification
**Difficulty:** 0.5 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.flag_inconsistent_examples` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:flag_inconsistent_examples` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[9, 12]` |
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
**Grants:** recovery.detect.rule_violation_index

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["recovery.flag_inconsistent_examples.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
