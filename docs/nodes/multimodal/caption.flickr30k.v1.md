# multimodal.caption.flickr30k.v1

**Version:** 1.0.0
**Modality:** multimodal
**Task:** alignment
**Difficulty:** 0.6 / 1.0

## Dataset

| Field | Value |
|-------|-------|
| Adapter | `hf.flickr30k` |
| License | See dataset card (Flickr30k research-only) |
| Source | [huggingface.co/datasets/nlphuji/flickr30k](https://huggingface.co/datasets/nlphuji/flickr30k) |

## Input Schema

| Property | Value |
|----------|-------|
| Shape | `[3, 224, 224]` |
| Dtype | `float32` |
| Range | `[0, 1]` |

## Evaluation

| Metric | Threshold |
|--------|-----------|
| caption_token_overlap | 0.3 |

## Prerequisites

None

## Competencies

**Requires:** (none)
**Grants:** multimodal.image.caption

## Usage

```python
import curriculumkit as curriculum

curriculum.run(["multimodal.caption.flickr30k.v1"], model=my_model, max_epochs=50)
```

## See also

- [Node registry](../index.md)
- [Capability nodes](../../concepts/nodes.md)
- [Getting started](../../getting-started.md)
