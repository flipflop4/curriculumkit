# causal.counterfactual.v1

**Version:** 1.0.0
**Modality:** causal
**Task:** classification
**Difficulty:** 0.6 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.causal_counterfactual` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:causal_counterfactual` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[5, 6]` |
| Dtype | `float32` |
| Range | `[-8, 8]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.5 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** causal.counterfactual.bucket

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["causal.counterfactual.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
