# Mix Stages

`curriculum.mix()` creates a runtime stage that interleaves samples from
multiple compatible nodes.

```python
import curriculumkit as curriculum


mixed_stage = curriculum.mix(
    "vision.handwriting.mnist",
    "vision.handwriting.fashion",
)
```

Use the mixed stage in the same list as node IDs:

```python
curriculum.run(
    [
        "vision.handwriting.mnist",
        "vision.handwriting.fashion",
        curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion"),
    ],
    model=model,
    max_epochs=30,
)
```

Source nodes must have compatible input and target schemas. MNIST and
Fashion-MNIST can be mixed because both use `[1, 28, 28]` inputs and 10 classes.
CIFAR-10 cannot be mixed with them without a separate adaptation layer because
it uses `[3, 32, 32]` inputs.

The mix ID is deterministic from the sorted source IDs. For the current MVP,
the mixed threshold defaults to the minimum threshold among the source nodes.

Use `weights=` to bias sampling between sources:

```python
curriculum.mix(
    "vision.handwriting.mnist",
    "vision.handwriting.fashion",
    weights=[0.7, 0.3],
)
```

Weights are normalised internally. `MixDataset.__len__` remains the sum of the
source lengths, but each index deterministically draws a source according to the
weights and then picks a sample within that source.

Use `threshold=` to derive the mixed threshold:

```python
curriculum.mix("a", "b", threshold="max")
curriculum.mix("a", "b", threshold="mean")
curriculum.mix("a", "b", threshold=0.8)
```

Accepted string values are `"min"`, `"max"`, and `"mean"`.

## See also

- [Capability nodes](nodes.md)
- [Progression and thresholds](progression.md)
- [Getting started](../getting-started.md)
