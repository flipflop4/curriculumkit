# meta.fewshot.omniglot.v1

**Version:** 1.0.0
**Modality:** meta
**Task:** few_shot
**Difficulty:** 0.65 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `synthetic.fewshot_omniglot` |
| License | MIT |
| Source | [github.com/brendenlake/omniglot](https://github.com/brendenlake/omniglot) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[4704]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.6 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** meta.fewshot.episodic

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["meta.fewshot.omniglot.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
