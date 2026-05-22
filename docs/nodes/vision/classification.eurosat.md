# vision.classification.eurosat

**Version:** 1.0.0
**Modality:** vision
**Task:** classification
**Difficulty:** 0.55 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.eurosat` |
| License | MIT |
| Source | [github.com/phelber/EuroSAT](https://github.com/phelber/EuroSAT) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[3, 64, 64]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.85 |

## Prerequisites

vision.classification.cifar10

## Competencies

**Requires:** vision.natural.classification
**Grants:** vision.remote_sensing.classification

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.classification.eurosat"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
