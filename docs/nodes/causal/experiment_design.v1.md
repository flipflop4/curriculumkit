# causal.experiment_design.v1

**Version:** 1.0.0
**Modality:** causal
**Task:** classification
**Difficulty:** 0.55 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.causal_experiment_design` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:causal_experiment_design` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[4, 4]` |
| Dtype | `float32` |
| Range | `[-3, 6]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.45 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** causal.experiment_design.greedy_oracle

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["causal.experiment_design.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
