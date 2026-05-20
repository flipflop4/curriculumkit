# Task 06 — Callback Interface

**Type:** Agent task  
**Prerequisites:** Tasks 04 and 05 complete — engine and evaluation runner exist.  
**Blocks:** Task 08 (integration).

---

## Objective

Formalise the `on_stage_complete` callback interface. The callback is the primary extensibility seam — it is where users add expert heads, prune weights, freeze layers, log to external systems, or modify the model between stages. The design must be forward-compatible with a future full training state object.

---

## Context

From `PLANNING/ai-curriculum-platform.md`:

> The platform does not care what happens inside the callback. This is intentional.

And on future state:

> A formal training state object is post-MVP scope. The callback boundary is where that additional state lives for now, managed by the user.

The post-MVP roadmap explicitly calls out that the callback signature should eventually accept and return a full state object:

```python
state = {
    "model": ...,
    "optimizer": ...,
    "memory": ...,
    "replay_buffer": ...,
    "metadata": ...
}
```

**v1 must not lock in `return model` as the only valid return.** Design the callback now so:
- Returning a model object directly works (v1 default)
- Returning a dict with `"model"` key also works (forward-compat with future state)
- The engine handles both transparently

This costs almost nothing in v1 and avoids a breaking change to user callback code later.

---

## Deliverables

```
core/
  callback.py        # CallbackResult, call_stage_callback(), validate_callback()
tests/
  test_callback.py
```

---

## File Specifications

### `core/callback.py`

```python
from core.evaluation import EvaluationResult

def call_stage_callback(
    callback,
    model,
    stage_id: str,
    eval_result: EvaluationResult,
) -> object:
    """
    Call the user's on_stage_complete callback.
    Accepts callbacks that return either a model or a state dict.
    Returns the model to carry forward.
    """
    if callback is None:
        return model

    result = callback(model, stage_id, _build_metrics_dict(eval_result))
    return _extract_model(result, model)


def _build_metrics_dict(eval_result: EvaluationResult) -> dict:
    return {
        "primary_metric": eval_result.primary_metric,
        "primary_score": eval_result.primary_score,
        "threshold": eval_result.threshold,
        "threshold_met": eval_result.threshold_met,
        "competencies": eval_result.competencies,
        "num_samples": eval_result.num_samples,
        "evaluation_seconds": eval_result.evaluation_seconds,
    }


def _extract_model(result, original_model):
    """
    Accept either:
      - A model object (returned directly)
      - A dict containing "model" key (forward-compat with future state object)
    Raise CallbackError if neither.
    """
    if result is None:
        raise CallbackError("Callback returned None. Return the model (or a state dict containing 'model').")
    if isinstance(result, dict):
        if "model" not in result:
            raise CallbackError("Callback returned a dict without a 'model' key.")
        return result["model"]
    return result


def validate_callback(callback) -> None:
    """Inspect the callback signature. Raise CallbackError if incompatible."""
    import inspect
    if callback is None:
        return
    sig = inspect.signature(callback)
    params = list(sig.parameters.keys())
    if len(params) < 3:
        raise CallbackError(
            f"on_stage_complete must accept 3 arguments: (model, stage, metrics). Got: {params}"
        )
```

### `core/exceptions.py` (update)

Add `CallbackError(CurriculumError)` to the exceptions module.

### Engine integration

In `core/engine.py`, replace any inline callback call with:

```python
from core.callback import call_stage_callback

model = call_stage_callback(on_stage_complete, model, stage_id, eval_result)
```

---

## Callback Contract (document in docstring and CONTRIBUTING.md)

```python
def my_callback(model, stage: str, metrics: dict):
    """
    Called after each stage completes.

    Args:
        model: The trained model at the end of this stage.
        stage: The stage node ID, e.g. "vision.handwriting.mnist".
        metrics: Dict containing primary_metric, primary_score, threshold,
                 threshold_met, competencies, num_samples, evaluation_seconds.

    Returns:
        The model to carry into the next stage.
        May also return a dict with "model" key for forward-compatibility
        with the future training state API.
    """
    return model
```

---

## Test Specification (`tests/test_callback.py`)

Tests must cover:
1. `call_stage_callback(None, model, stage_id, eval_result)` returns the original model unchanged
2. Callback returning model directly: model is passed to next stage correctly
3. Callback returning `{"model": modified_model, "optimizer": ...}`: engine extracts `model` key
4. Callback returning `None` raises `CallbackError`
5. Callback returning `{}` (dict without "model" key) raises `CallbackError`
6. `_build_metrics_dict(eval_result)` contains all required keys
7. `validate_callback` raises `CallbackError` for a callback with fewer than 3 parameters
8. `validate_callback(None)` does not raise
9. Callback can modify model in-place: modifications persist (object identity)
10. Callback is called with the correct `stage` string (node ID, not index)

---

## Acceptance Criteria

- `python -m pytest tests/test_callback.py` passes (10/10 tests)
- `python -m pytest tests/test_engine.py` still passes (engine uses `call_stage_callback`)
- The callback contract is documented in `core/callback.py` docstring

---

## Do Not

- Pass optimizer state to the callback in v1 (the reserved pattern is in the return type, not the input)
- Implement async callbacks
- Implement callback chaining (multiple callbacks per stage)
- Catch exceptions inside the callback — let them propagate and be caught by the engine's stage failure handler
