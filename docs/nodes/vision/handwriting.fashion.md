# vision.handwriting.fashion

**Version:** 1.0.0  
**Modality:** vision  
**Task:** classification  
**Difficulty:** 0.35 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.fashionmnist` |
| License | MIT |
| Source | [github.com/zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[1, 28, 28]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.88 |

## Prerequisites

vision.handwriting.mnist

## Competencies

**Requires:** vision.handwriting.recognition  
**Grants:** vision.clothing.classification

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.handwriting.fashion"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
