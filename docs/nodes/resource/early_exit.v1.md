# resource.early_exit.v1

**Version:** 1.0.0
**Modality:** resource
**Task:** classification
**Difficulty:** 0.65 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.early_exit` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:early_exit` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[6, 8]` |
| Dtype | `float32` |
| Range | `[-1, 2]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| early_exit_score | 0.45 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** resource.early_exit.streaming_commitment

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["resource.early_exit.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
