# vision.classification.gtsrb

**Version:** 1.0.0  
**Modality:** vision  
**Task:** classification  
**Difficulty:** 0.5 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.gtsrb` |
| License | CC-BY-4.0 |
| Source | [benchmark.ini.rub.de/gtsrb_news.html](https://benchmark.ini.rub.de/gtsrb_news.html) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[3, 32, 32]` |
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
**Grants:** vision.signage.classification

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.classification.gtsrb"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
