# Progression & Thresholds

Each node defines an evaluation threshold. A stage completes when the validation score reaches that threshold, or when `max_epochs` is reached.

```python
curriculum.run(
    ["vision.handwriting.mnist"],
    model=model,
    progression_threshold=None,
    max_epochs=30,
)
```

`progression_threshold=None` uses each node's own threshold. Passing a float overrides it for the run.
