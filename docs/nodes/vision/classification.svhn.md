# vision.classification.svhn

**Version:** 1.0.0  
**Modality:** vision  
**Task:** classification  
**Difficulty:** 0.45 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.svhn` |
| License | free-for-non-commercial-research |
| Source | [ufldl.stanford.edu/housenumbers](http://ufldl.stanford.edu/housenumbers/) |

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

vision.handwriting.mnist

## Competencies

**Requires:** vision.handwriting.recognition  
**Grants:** vision.natural.digit.recognition

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.classification.svhn"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
