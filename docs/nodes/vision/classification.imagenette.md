# vision.classification.imagenette

**Version:** 1.0.0
**Modality:** vision
**Task:** classification
**Difficulty:** 0.62 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.imagenette` |
| License | Apache-2.0 |
| Source | [github.com/fastai/imagenette](https://github.com/fastai/imagenette) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[3, 160, 160]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.75 |

## Prerequisites

vision.classification.stl10

## Competencies

**Requires:** vision.natural.classification.96px
**Grants:** vision.imagenet.subset.classification

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.classification.imagenette"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
