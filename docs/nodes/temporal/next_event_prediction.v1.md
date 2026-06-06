# temporal.next_event_prediction.v1

**Version:** 1.0.0
**Modality:** temporal
**Task:** classification
**Difficulty:** 0.45 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.next_event_prediction` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:next_event_prediction` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[16, 5]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.6 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** temporal.next_event.interleaved_streams

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["temporal.next_event_prediction.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
