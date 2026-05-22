# multimodal.av_sync.ucf101.v1

**Version:** 1.0.0
**Modality:** multimodal
**Task:** alignment
**Difficulty:** 0.65 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchvision.ucf101` |
| License | Research-only; see UCF101 license |
| Source | [www.crcv.ucf.edu/data/UCF101.php](https://www.crcv.ucf.edu/data/UCF101.php) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[16, 3, 112, 112]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.7 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** multimodal.av.synchronisation

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["multimodal.av_sync.ucf101.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
