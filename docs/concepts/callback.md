# The Callback

`on_stage_complete` runs after each completed stage.

```python
def on_stage_complete(model, stage, metrics):
    print(stage, metrics["primary_score"])
    return model
```

The callback receives the model, node ID, and a metrics dict. It may return the model directly or a dict containing `"model"` for forward compatibility with future training state.
