# memory.delayed_recall.v1

**Version:** 1.0.0
**Modality:** memory
**Task:** sequence_recall
**Difficulty:** 0.4 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.delayed_recall` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:delayed_recall` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[5, 16]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.85 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** memory.delayed.recall

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["memory.delayed_recall.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
