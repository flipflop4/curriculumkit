# vision.classification.dtd

**Version:** 1.0.0
**Modality:** vision
**Task:** classification
**Difficulty:** 0.7 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.dtd` |
| License | See dataset terms |
| Source | [www.robots.ox.ac.uk/~vgg/data/dtd](https://www.robots.ox.ac.uk/~vgg/data/dtd/) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[3, 224, 224]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.55 |

## Prerequisites

vision.classification.imagenette

## Competencies

**Requires:** vision.imagenet.subset.classification
**Grants:** vision.texture.classification

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.classification.dtd"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
