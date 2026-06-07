# causal.spurious_correlation.v1

**Version:** 1.0.0
**Modality:** causal
**Task:** classification
**Difficulty:** 0.5 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.causal_spurious_correlation` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:causal_spurious_correlation` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[8]` |
| Dtype | `float32` |
| Range | `[-3, 3]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.65 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** causal.spurious_correlation.shortcut_resistance

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["causal.spurious_correlation.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
