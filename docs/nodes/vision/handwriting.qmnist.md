# vision.handwriting.qmnist

**Version:** 1.0.0  
**Modality:** vision  
**Task:** classification  
**Difficulty:** 0.17 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.qmnist` |
| License | CC-BY-SA-3.0 |
| Source | [github.com/facebookresearch/qmnist](https://github.com/facebookresearch/qmnist) |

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

curriculum.run(["vision.handwriting.qmnist"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
