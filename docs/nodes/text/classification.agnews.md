# text.classification.agnews

**Version:** 1.0.0
**Modality:** text
**Task:** classification
**Difficulty:** 0.35 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `hf.ag_news` |
| License | See dataset card |
| Source | [huggingface.co/datasets/ag_news](https://huggingface.co/datasets/ag_news) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[512]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.85 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** text.news.classification

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["text.classification.agnews"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
