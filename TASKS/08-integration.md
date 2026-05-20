# Task 08 — End-to-End Integration

**Type:** Agent task  
**Prerequisites:** Tasks 02–07 complete — all components exist.  
**Blocks:** Tasks 09, 10.

---

## Objective

Wire together all components into a working `curriculum.run()` call and verify the complete MVP end-to-end. This task produces the integration test suite and confirms the system works as a whole, not just component-by-component.

---

## Context

From `PLANNING/ai-curriculum-platform.md`, the MVP target:

> A user trains a model through a two-stage progressive curriculum — MNIST then Fashion-MNIST — with automatic threshold-based advancement and optional callback, without writing any dataset loading or eval loop code.

This task is the **acceptance gate for the MVP**. If `tests/test_integration.py` passes, the MVP is complete.

The integration test must not use real datasets (no internet). Use synthetic data. The `examples/mnist_to_fashion.py` file is not a test — it is a documentation artifact that shows real usage. It is not expected to run in CI.

---

## Deliverables

```
tests/
  test_integration.py    # MVP acceptance test suite
core/
  __init__.py            # Final top-level API surface — review and clean up
curriculum/
  __init__.py            # Top-level package — imports run, mix, CurriculumEngine
```

The package is `curriculumkit`. The top-level import is `import curriculumkit as curriculum` (examples use this alias throughout). Internal modules (`core/`, `adapters/`) are always referenced by their actual names.

---

## Integration Test Scenarios

### Scenario 1: Basic two-stage progression

```python
stages = ["vision.handwriting.mnist", "vision.handwriting.fashion"]
results = curriculum.run(stages, model=simple_model, max_epochs=5)
assert len(results) == 2
assert results[0].node_id == "vision.handwriting.mnist"
assert results[1].node_id == "vision.handwriting.fashion"
assert isinstance(results[0].evaluation.primary_score, float)
```

### Scenario 2: Threshold-based advancement

Configure a mock trainer that returns high accuracy on epoch 3. Verify that the engine advances before `max_epochs` when threshold is met. Verify `threshold_met=True` in `StageResult`.

### Scenario 3: max_epochs escape

Configure a mock trainer that always returns accuracy below threshold. Verify the engine advances after `max_epochs` epochs. Verify `threshold_met=False`.

### Scenario 4: Callback called and model modified

```python
modified = []

def my_callback(model, stage, metrics):
    modified.append(stage)
    return model

curriculum.run(stages, model=simple_model, max_epochs=2, on_stage_complete=my_callback)
assert modified == ["vision.handwriting.mnist", "vision.handwriting.fashion"]
```

### Scenario 5: Callback returns state dict

```python
def state_callback(model, stage, metrics):
    return {"model": model, "custom_data": "anything"}

results = curriculum.run(stages, model=simple_model, max_epochs=2, on_stage_complete=state_callback)
assert len(results) == 2  # no error
```

### Scenario 6: Mix stage in sequence

```python
stages = [
    "vision.handwriting.mnist",
    "vision.handwriting.fashion",
    curriculum.mix("vision.handwriting.mnist", "vision.handwriting.fashion"),
]
results = curriculum.run(stages, model=simple_model, max_epochs=2)
assert len(results) == 3
assert results[2].node_id.startswith("mix.")
```

### Scenario 7: Weight carry-forward

Track a specific parameter value before and after stage 1. Confirm the model passed into stage 2 has the post-stage-1 weights, not fresh weights.

### Scenario 8: Version-pinned stage IDs

```python
curriculum.run(["vision.handwriting.mnist==1.0.0"], model=simple_model, max_epochs=2)
```

Should resolve correctly and not raise.

### Scenario 9: Stage failure produces checkpoint and descriptive error

Inject a trainer that raises `RuntimeError("simulated GPU OOM")` on epoch 2 of stage 2. Verify:
- Stage 1 result is in the returned list (or recoverable from checkpoint)
- `CurriculumStageError` is raised with the stage ID and original error message in the message
- A checkpoint file exists for stage 1

### Scenario 10: Unknown node ID raises immediately

```python
with pytest.raises(CurriculumConfigError):
    curriculum.run(["vision.nonexistent.node"], model=simple_model)
```

---

## API Surface Review

Before writing the integration tests, review the public API surface:

```python
import curriculum

curriculum.run(...)           # ✓ main entry point
curriculum.mix(...)           # ✓ mix primitive
curriculum.CurriculumEngine   # ✓ class for advanced use
curriculum.register_metric    # ✓ extension point
```

From `core/exceptions.py`:
```python
from curriculum import CurriculumStageError, CurriculumConfigError, CallbackError
```

Ensure all of these are importable from the top-level package. Update `curriculum/__init__.py` accordingly.

---

## `examples/mnist_to_fashion.py` — real run verification

This file was fully specified in Task 01. By Task 08 the library is complete — verify it actually runs:

```bash
pip install -e .
python examples/mnist_to_fashion.py
```

Expected: training output appears for each stage, datasets download automatically, the run completes and prints the summary table. If it does not run, fix it before marking Task 08 complete. This is not optional.

The script uses real datasets (MNIST + Fashion-MNIST via torchvision, ~80MB on first run). This is intentional. The mock tests verify correctness; this script verifies the real experience.

---

## Acceptance Criteria

- `python -m pytest tests/test_integration.py` passes (10/10 scenarios)
- `python -m pytest` (all tests) passes without any failures
- `python examples/mnist_to_fashion.py` runs to completion, prints per-epoch training output, and prints the summary table — **this is a required acceptance criterion, not optional**
- `import curriculumkit as curriculum; curriculum.run; curriculum.mix` works in a Python REPL
- No circular imports across the package

---

## Do Not

- Mark this task complete if `examples/mnist_to_fashion.py` does not run end-to-end
- Make `tests/test_integration.py` download real datasets (CI must stay offline)
- Implement any new features — this task is integration only
- Add any new public API surface not already implemented in Tasks 02–07
- Add CIFAR-10 to the integration test (it's in the examples, but not the MVP test gate)
