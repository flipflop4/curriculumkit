# text.classification.imdb

**Version:** 1.0.0
**Modality:** text
**Task:** classification
**Difficulty:** 0.45 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `hf.imdb` |
| License | See dataset card |
| Source | [huggingface.co/datasets/imdb](https://huggingface.co/datasets/imdb) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[512]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| accuracy | 0.8 |

## Prerequisites

text.classification.agnews

## Competencies

**Requires:** text.news.classification
**Grants:** text.sentiment.classification

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["text.classification.imdb"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
