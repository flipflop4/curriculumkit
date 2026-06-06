# Progression And Thresholds

Each node defines a primary evaluation metric and threshold. A stage completes
when validation reaches the threshold or when `max_epochs` is reached.

```python
curriculum.run(
    ["vision.handwriting.mnist"],
    model=model,
    progression_threshold=None,
    max_epochs=30,
)
```

`progression_threshold=None` uses the threshold from each node spec. Passing a
float overrides the node thresholds for that run:

```python
curriculum.run(
    ["vision.handwriting.mnist", "vision.handwriting.fashion"],
    model=model,
    progression_threshold=0.9,
    max_epochs=30,
)
```

Pass a list to set thresholds per stage. `None` entries still use the node's
declared threshold:

```python
curriculum.run(
    ["vision.handwriting.mnist", "vision.handwriting.fashion"],
    model=model,
    progression_threshold=[None, 0.85],
)
```

Use `early_stopping_patience=` to stop a stage when validation no longer
improves. `early_stopping_delta=` controls the minimum improvement counted as
progress.

Weights carry forward because the same model object is passed from stage to
stage. The engine does not reinitialize the model between nodes.

```text
Stage 1/2 — vision.handwriting.mnist
  Epoch  1/30 | loss: 0.4127 | val_accuracy: 0.9312  ✓ threshold met (0.92)
  Completed in 1 epochs.

Stage 2/2 — vision.handwriting.fashion
  Epoch  1/30 | loss: 0.7038 | val_accuracy: 0.8124
```

In this example, Fashion-MNIST starts from the weights learned on MNIST. That is
the core curriculum behaviour.

## Interleaving and spirals

Beyond the linear list, `curriculumkit` exposes two structural-stress
sequencing primitives:

- `interleave(*stages, cycles=2)` alternates through its children for the
  given number of cycles. It biases toward catastrophic-forgetting stress
  by forcing the model to switch contexts repeatedly.
- `spiral(*stages, period=1, revisits=1)` emits the sequence once, then
  revisits it again `revisits` more times. It models consolidation by
  bringing the model back to earlier nodes after later ones complete.

Both primitives flatten into the same linear stage list the engine
already consumes, so the engine itself stays untouched. They are purely
additive and can be nested freely.

```python
from curriculumkit import interleave, run, spiral

# Alternate between MNIST and Fashion-MNIST for three rounds.
run(
    [interleave("vision.handwriting.mnist", "vision.handwriting.fashion", cycles=3)],
    model=model,
)
```

```python
# Train through three nodes, then revisit the same trio once more.
run(
    [
        spiral(
            "vision.handwriting.mnist",
            "vision.handwriting.fashion",
            "vision.classification.cifar10",
            revisits=1,
        )
    ],
    model=model,
)
```

Nesting is supported. The flattened stage list is what the engine sees,
so combining the two primitives composes naturally:

```python
# Interleave MNIST and Fashion twice, then revisit that whole block.
run(
    [
        spiral(
            interleave("vision.handwriting.mnist", "vision.handwriting.fashion"),
            "vision.classification.cifar10",
            revisits=1,
        )
    ],
    model=model,
)
```

Existing `run(["a", "b"], model)` calls are unchanged: a list of plain
node IDs (and `mix(...)` stages) flattens to itself.

## See also

- [Curriculum engine](engine.md)
- [Callbacks](callback.md)
- [Versioning](versioning.md)
