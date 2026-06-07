# analogy.bongard.v1

**Version:** 1.0.0
**Modality:** analogy
**Task:** classification
**Difficulty:** 0.55 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.bongard_analogy` |
| License | Apache-2.0 (curriculumkit procedural generator) |
| Source | `urn:curriculumkit:synthetic:bongard_analogy` |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[13, 8, 8]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.7 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** analogy.bongard.rule_classification

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["analogy.bongard.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
