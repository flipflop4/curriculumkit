# commitment.consistency_under_permutation.v1

**Version:** 1.0.0
**Modality:** commitment
**Task:** classification
**Difficulty:** 0.45 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.consistency_under_permutation` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:consistency_under_permutation` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[16]` |
| Dtype | `float32` |
| Range | `[-1, 2]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| consistency_under_pairing | 0.5 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** commitment.permutation_invariance

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["commitment.consistency_under_permutation.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
