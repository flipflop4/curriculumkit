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
the core curriculum behavior.

## See also

- [Curriculum engine](engine.md)
- [Callbacks](callback.md)
- [Versioning](versioning.md)
