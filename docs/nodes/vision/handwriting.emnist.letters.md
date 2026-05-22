# vision.handwriting.emnist.letters

**Version:** 1.0.0  
**Modality:** vision  
**Task:** classification  
**Difficulty:** 0.3 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.emnist_letters` |
| License | free-for-research |
| Source | [www.nist.gov/itl/products-and-services/emnist-dataset](https://www.nist.gov/itl/products-and-services/emnist-dataset) |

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
**Grants:** vision.character.recognition

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.handwriting.emnist.letters"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
