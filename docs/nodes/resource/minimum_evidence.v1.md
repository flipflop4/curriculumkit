# resource.minimum_evidence.v1

**Version:** 1.0.0
**Modality:** resource
**Task:** classification
**Difficulty:** 0.45 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.minimum_evidence` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:minimum_evidence` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[16]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.3 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** resource.changepoint.bit_sequence

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["resource.minimum_evidence.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
