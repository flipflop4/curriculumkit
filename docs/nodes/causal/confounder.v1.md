# causal.confounder.v1

**Version:** 1.0.0
**Modality:** causal
**Task:** classification
**Difficulty:** 0.5 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.causal_confounder` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:causal_confounder` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[3, 32]` |
| Dtype | `float32` |
| Range | `[-8, 8]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.7 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** causal.confounder.binary

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["causal.confounder.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
