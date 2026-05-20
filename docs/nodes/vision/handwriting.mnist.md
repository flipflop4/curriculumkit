# vision.handwriting.mnist

**Version:** 1.0.0  
**Modality:** vision  
**Task:** classification  
**Difficulty:** 0.15 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.mnist` |
| License | CC-BY-SA-3.0 |
| Source | [yann.lecun.com/exdb/mnist](http://yann.lecun.com/exdb/mnist/) |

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

None

## Competencies

**Requires:** (none)  
**Grants:** vision.handwriting.recognition

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["vision.handwriting.mnist"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
