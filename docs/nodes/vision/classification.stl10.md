# vision.classification.stl10

**Version:** 1.0.0  
**Modality:** vision  
**Task:** classification  
**Difficulty:** 0.5 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.stl10` |
| License | free-for-non-commercial-research |
| Source | [cs.stanford.edu/~acoates/stl10](https://cs.stanford.edu/~acoates/stl10/) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[3, 96, 96]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.7 |

## Prerequisites

vision.classification.cifar10

## Competencies

**Requires:** vision.natural.classification  
**Grants:** vision.natural.classification.96px

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.classification.stl10"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
