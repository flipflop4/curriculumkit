# vision.recognition.omniglot

**Version:** 1.0.0  
**Modality:** vision  
**Task:** classification  
**Difficulty:** 0.55 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.omniglot` |
| License | MIT |
| Source | [github.com/brendenlake/omniglot](https://github.com/brendenlake/omniglot) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[1, 64, 64]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.4 |

## Prerequisites

None

## Competencies

**Requires:** (none)  
**Grants:** vision.character.fewshot

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.recognition.omniglot"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
