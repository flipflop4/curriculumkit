# vision.handwriting.semeion

**Version:** 1.0.0  
**Modality:** vision  
**Task:** classification  
**Difficulty:** 0.22 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.semeion` |
| License | UCI-ML |
| Source | [archive.ics.uci.edu/ml/datasets/Semeion+Handwritten+Digit](https://archive.ics.uci.edu/ml/datasets/Semeion+Handwritten+Digit) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[1, 28, 28]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.85 |

## Prerequisites

vision.handwriting.mnist

## Competencies

**Requires:** vision.handwriting.recognition  
**Grants:** vision.handwriting.recognition

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.handwriting.semeion"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
