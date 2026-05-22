# audio.classification.speechcommands.v2

**Version:** 1.0.0
**Modality:** audio
**Task:** classification
**Difficulty:** 0.45 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `torchaudio.speechcommands_v2` |
| License | Creative Commons BY 4.0 |
| Source | [www.tensorflow.org/datasets/catalog/speech_commands](https://www.tensorflow.org/datasets/catalog/speech_commands) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[1, 16000]` |
| Dtype | `float32` |
| Range | `[-1, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.8 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** audio.keyword.classification

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["audio.classification.speechcommands.v2"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
