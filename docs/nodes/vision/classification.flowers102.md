# vision.classification.flowers102

**Version:** 1.0.0
**Modality:** vision
**Task:** classification
**Difficulty:** 0.68 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.flowers102` |
| License | CC-BY-SA-2.0 |
| Source | [www.robots.ox.ac.uk/~vgg/data/flowers/102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[3, 224, 224]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.7 |

## Prerequisites

vision.classification.imagenette

## Competencies

**Requires:** vision.imagenet.subset.classification
**Grants:** vision.finegrained.flower.classification

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.classification.flowers102"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
