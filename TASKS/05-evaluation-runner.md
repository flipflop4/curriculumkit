# Task 05 — Evaluation Runner

**Type:** Agent task  
**Prerequisites:** Tasks 03 and 04 complete — adapters and engine exist.  
**Blocks:** Task 08 (integration).

---

## Objective

Extract and formalise the evaluation logic into a standalone `core/evaluation.py` module. The evaluation runner must be architecture-agnostic (it only calls `model(batch)` and computes metrics), resumable, and designed to support multidimensional competency profiles in future.

---

## Context

From `PLANNING/ai-curriculum-platform.md`:

> **Evaluation should measure transfer, not just accuracy.**  
> The platform records transfer characteristics rather than scoring them.

And on competency profiles:
> A future node should be able to expose `competencies: {shape_recognition: 0.82, noise_robustness: 0.44, ...}`

In v1, the engine's `_evaluate()` function handles only `metric: "accuracy"`. This task makes evaluation a proper module that:
1. Supports additional metrics easily (extensible registry)
2. Returns a structured `EvaluationResult` (not just a float) — this is what the callback receives
3. Reserves the field for multidimensional competency scores

The evaluation runner is not a separate process or service — it is a module called synchronously by the engine.

---

## Deliverables

```
core/
  evaluation.py      # EvaluationResult dataclass + Evaluator class
tests/
  test_evaluation.py
```

---

## File Specifications

### `core/evaluation.py`

```python
@dataclass
class EvaluationResult:
    node_id: str
    node_version: str
    split: str                          # "val" or "test"
    primary_metric: str                 # e.g. "accuracy"
    primary_score: float                # scalar
    threshold: float
    threshold_met: bool
    competencies: dict[str, float]      # reserved — empty dict in v1
    raw_predictions: list | None        # optional, for debugging
    num_samples: int
    evaluation_seconds: float           # wall time for this evaluation pass
```

### `Evaluator` class

```python
class Evaluator:
    def __init__(self, node_spec: dict):
        self.node_spec = node_spec

    def evaluate(
        self,
        model,
        dataloader: torch.utils.data.DataLoader,
        split: str = "val",
        store_predictions: bool = False,
    ) -> EvaluationResult:
        ...
```

The evaluator reads `node_spec["evaluation"]["metric"]` and `node_spec["evaluation"]["threshold"]` to determine what to compute and what counts as passing.

### Metric registry

Implement a simple metric registry:

```python
METRIC_REGISTRY = {
    "accuracy": _compute_accuracy,
}

def register_metric(name: str, fn: callable):
    """Allow SDK contributors to register custom metrics."""
    METRIC_REGISTRY[name] = fn
```

`_compute_accuracy(predictions, targets) -> float`: standard top-1 accuracy.

### Engine integration

In `core/engine.py`, replace the inline `_evaluate()` function with:

```python
from core.evaluation import Evaluator

evaluator = Evaluator(node_spec)
eval_result = evaluator.evaluate(model, val_dataloader)
```

The `StageResult` should store the full `EvaluationResult` instead of just `final_metric: float`. Update `StageResult` accordingly:

```python
@dataclass
class StageResult:
    node_id: str
    node_version: str
    epochs_run: int
    threshold_met: bool
    metrics_history: list[dict]
    evaluation: EvaluationResult       # replaces final_metric
    checkpoint_path: str | None
```

This is a breaking change to `StageResult` — update `tests/test_engine.py` to match.

---

## Test Specification (`tests/test_evaluation.py`)

Tests must use mock models and synthetic dataloaders — no real datasets.

Tests must cover:
1. `Evaluator.evaluate()` returns an `EvaluationResult` with correct structure
2. `threshold_met=True` when `primary_score >= threshold`
3. `threshold_met=False` when `primary_score < threshold`
4. `competencies` is an empty dict in v1 (reserved field present but empty)
5. `num_samples` equals the number of samples in the dataloader
6. `evaluation_seconds` is a positive float
7. Unknown metric name raises `CurriculumConfigError`
8. `register_metric("f1", custom_fn)` registers and is called correctly
9. `store_predictions=True` populates `raw_predictions`
10. `store_predictions=False` leaves `raw_predictions` as None

---

## Acceptance Criteria

- `python -m pytest tests/test_evaluation.py` passes (10/10 tests)
- `python -m pytest tests/test_engine.py` still passes after the `StageResult` update
- `EvaluationResult` is the type stored in `StageResult.evaluation`

---

## Do Not

- Implement GPU-specific evaluation paths (use `.cpu()` where needed, but don't add device management logic)
- Compute competency scores in v1 — `competencies` is always `{}`
- Add distributed evaluation (multi-GPU, etc.)
- Implement AUC, F1, or other metrics beyond accuracy (register_metric provides the extension point — don't pre-populate)
