# vision.handwriting.usps

**Version:** 1.0.0  
**Modality:** vision  
**Task:** classification  
**Difficulty:** 0.2 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.usps` |
| License | free-for-research |
| Source | [www.kaggle.com/datasets/bistaumanga/usps-dataset](https://www.kaggle.com/datasets/bistaumanga/usps-dataset) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[1, 28, 28]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.9 |

## Prerequisites

vision.handwriting.mnist

## Competencies

**Requires:** vision.handwriting.recognition  
**Grants:** vision.handwriting.recognition

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.handwriting.usps"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
