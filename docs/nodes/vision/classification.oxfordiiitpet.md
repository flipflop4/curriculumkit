# vision.classification.oxfordiiitpet

**Version:** 1.0.0
**Modality:** vision
**Task:** classification
**Difficulty:** 0.65 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.oxford_iiit_pet` |
| License | CC-BY-SA-4.0 |
| Source | [www.robots.ox.ac.uk/~vgg/data/pets](https://www.robots.ox.ac.uk/~vgg/data/pets/) |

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
**Grants:** vision.finegrained.pet.classification

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.classification.oxfordiiitpet"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
