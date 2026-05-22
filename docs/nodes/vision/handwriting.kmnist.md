# vision.handwriting.kmnist

**Version:** 1.0.0  
**Modality:** vision  
**Task:** classification  
**Difficulty:** 0.18 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.kmnist` |
| License | CC-BY-SA-4.0 |
| Source | [github.com/rois-codh/kmnist](https://github.com/rois-codh/kmnist) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[1, 28, 28]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.92 |

## Prerequisites

vision.handwriting.mnist

## Competencies

**Requires:** vision.handwriting.recognition  
**Grants:** vision.handwriting.recognition

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.handwriting.kmnist"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
