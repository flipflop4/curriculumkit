# vision.classification.food101

**Version:** 1.0.0
**Modality:** vision
**Task:** classification
**Difficulty:** 0.75 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.food101` |
| License | See dataset terms |
| Source | [data.vision.ee.ethz.ch/cvl/datasets_extra/food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) |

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
**Grants:** vision.food.classification

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.classification.food101"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
