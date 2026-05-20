# module.mix

`curriculum.mix()` creates a runtime stage that interleaves multiple compatible nodes.

```python
curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion")
```

The mix ID is deterministic from the sorted source IDs. Source nodes must have compatible input and target schemas.
