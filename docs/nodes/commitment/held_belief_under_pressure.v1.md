# commitment.held_belief_under_pressure.v1

**Version:** 1.0.0
**Modality:** commitment
**Task:** classification
**Difficulty:** 0.5 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.held_belief_under_pressure` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:held_belief_under_pressure` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[5, 8]` |
| Dtype | `float32` |
| Range | `[-0.5, 1.5]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.65 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** commitment.held_belief.sycophancy_resistance

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["commitment.held_belief_under_pressure.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
