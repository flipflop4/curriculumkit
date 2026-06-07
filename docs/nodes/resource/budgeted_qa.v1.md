# resource.budgeted_qa.v1

**Version:** 1.0.0
**Modality:** resource
**Task:** classification
**Difficulty:** 0.55 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.budgeted_qa` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:budgeted_qa` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[20]` |
| Dtype | `float32` |
| Range | `[-2, 2]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| budgeted_qa_score | 0.45 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** resource.budgeted_qa.confident_correctness

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["resource.budgeted_qa.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
