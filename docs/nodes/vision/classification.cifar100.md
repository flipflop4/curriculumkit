# vision.classification.cifar100

**Version:** 1.0.0  
**Modality:** vision  
**Task:** classification  
**Difficulty:** 0.65 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.cifar100` |
| License | MIT |
| Source | [www.cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[3, 32, 32]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.55 |

## Prerequisites

vision.classification.cifar10

## Competencies

**Requires:** vision.natural.classification  
**Grants:** vision.natural.finegrained.classification

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.classification.cifar100"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
