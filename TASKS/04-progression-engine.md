# Task 04 — Progression Engine

**Type:** Agent task  
**Prerequisites:** Tasks 02 and 03 complete — node schema, canonical specs, and adapters exist.  
**Blocks:** Tasks 06, 07, 08.

---

## Objective

Implement the curriculum progression engine: stage sequencing, threshold-based advancement, max_epochs escape, weight carry-forward between stages, and deterministic failure/resume behavior. This task does not include the callback interface (Task 06) or module.mix (Task 07).

---

## Context

From `PLANNING/ai-curriculum-platform.md`:

> If a model plateaus and never reaches threshold, `max_epochs` prevents indefinite stalling. Both parameters are required.

The engine orchestrates — it does not implement model training. The user provides a model and an optional `trainer` callable. The engine calls the trainer for each epoch, evaluates, checks the threshold, and advances or stops.

**Critical design decisions for this task:**

### Framework and training protocol

**curriculumkit v1 is PyTorch. This is not a limitation to work around — it is the declared scope.**

The engine assumes:
- `model` is a `torch.nn.Module`
- `model.parameters()` is callable
- The default training loop uses CrossEntropyLoss and Adam

The `trainer=` parameter exists for user customisation (custom optimizers, schedulers, mixed precision, etc.), not for framework abstraction. Do not add JAX or TensorFlow abstractions. Do not hedge the documentation with "in v1" language — just say PyTorch.

```python
curriculum.run(
    stages,
    model=my_model,
    trainer=None,     # if None, use the built-in PyTorch training loop
    ...
)
```

The `trainer` callable signature:

```python
def trainer(model, dataloader, epoch: int) -> float:
    """Train for one epoch. Return the mean training loss."""
    ...
```

The engine calls `trainer(model, train_dataloader, epoch)` once per epoch. If `trainer=None`, the built-in loop runs: CrossEntropyLoss, Adam (lr=1e-3), one full pass over the dataloader.

### DAG-readiness

The v1 stage scheduler is a linear sequence iterator. But design `StageScheduler` as a class with a `__next__` method so it can be subclassed for DAG traversal without changing the engine. Do not implement DAG traversal — just ensure the interface doesn't foreclose it.

### Failure and resume

When a stage fails (exception from trainer, corrupt model, etc.), the engine must:
1. Save a checkpoint of the last successfully completed stage
2. Raise `CurriculumStageError` with: stage ID, epoch number, exception message
3. Leave the checkpoint file at a deterministic path so the run can be resumed

Checkpoint path: `~/.curriculum/checkpoints/<run_id>/<stage_id>.pt`

`run_id` is a UUID generated at the start of `curriculum.run()`.

---

## Deliverables

```
core/
  __init__.py
  engine.py        # CurriculumEngine class with run() method
  stage.py         # Stage dataclass
  scheduler.py     # StageScheduler (linear sequence iterator)
  checkpoint.py    # save_checkpoint / load_checkpoint functions
  exceptions.py    # CurriculumStageError, CurriculumConfigError
  node_loader.py   # Load and validate node JSON from nodes/ directory
tests/
  test_engine.py
```

---

## File Specifications

### `core/stage.py`

```python
@dataclass
class StageResult:
    node_id: str
    node_version: str
    epochs_run: int
    final_metric: float       # e.g. validation accuracy
    threshold_met: bool
    metrics_history: list[dict]   # one dict per epoch: {"epoch": int, "train_loss": float, "val_metric": float}
    checkpoint_path: str | None
```

### `core/scheduler.py`

```python
class StageScheduler:
    def __init__(self, stage_ids: list[str]):
        ...

    def __iter__(self):
        ...

    def __next__(self) -> str:
        """Return the next stage ID, or raise StopIteration."""
        ...
```

Stage IDs may include version pinning: `"vision.handwriting.mnist==1.0.0"`. The scheduler parses this and the node loader resolves it.

### `core/node_loader.py`

Loads node JSON from `nodes/<modality>/<rest>.json`. Validates against `nodes/schema.json`. Handles version pinning. Raises `CurriculumConfigError` if the node file does not exist or fails schema validation.

Node ID → file path mapping: `vision.handwriting.mnist` → `nodes/vision/handwriting.mnist.json`

### `core/engine.py`

```python
class CurriculumEngine:
    def run(
        self,
        stages: list[str],
        model,                          # torch.nn.Module
        train_ratio: float = 0.8,
        progression_threshold: float | None = None,
        max_epochs: int = 50,
        auto_advance: bool = True,
        on_stage_complete=None,         # callback — handled in Task 06
        trainer=None,                   # callable(model, dataloader, epoch) -> loss, or None
        batch_size: int = 32,
        data_root: str = "~/.curriculum/data",
    ) -> list[StageResult]:
        ...
```

The `on_stage_complete` parameter is accepted here but its logic is implemented in Task 06. For now, if `on_stage_complete` is not None, call it with `(model, stage_id, metrics_dict)` and use the return value as the new model. If it returns a dict instead of a model, extract `dict["model"]` (forward-compatible with the future full state object).

### `core/checkpoint.py`

```python
def save_checkpoint(model, stage_result: StageResult, run_id: str) -> str:
    """Save model weights + stage result. Return checkpoint path."""
    ...

def load_checkpoint(checkpoint_path: str) -> tuple[dict, StageResult]:
    """Load model state_dict and stage result from checkpoint."""
    ...
```

Use `torch.save` / `torch.load`. The checkpoint file contains: `{"state_dict": ..., "stage_result": dataclasses.asdict(stage_result)}`.

### Default training loop (inside `engine.py`)

The default trainer is a stateful callable class — the optimizer is created once per stage (not per epoch) so Adam's momentum and adaptive rates accumulate correctly across epochs. Without this, the model will not converge.

```python
class _DefaultTrainer:
    """Built-in PyTorch trainer. One instance per stage — optimizer persists across epochs."""

    def __init__(self, model):
        self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        self.criterion = torch.nn.CrossEntropyLoss()

    def __call__(self, model, dataloader, epoch: int) -> float:
        model.train()
        total_loss = 0.0
        for batch in dataloader:
            obs = batch["observation"]
            targets = batch["target"]
            self.optimizer.zero_grad()
            output = model(obs)
            loss = self.criterion(output, targets)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(dataloader)
```

A new `_DefaultTrainer` is created at the start of each stage. Model weights carry forward between stages; optimizer state does not. This is intentional: each stage is a new optimisation problem from a warm-weight starting point.

If `trainer=` is provided by the user, it is used as-is and `_DefaultTrainer` is never instantiated. The user-supplied trainer is called with `(model, dataloader, epoch)` each epoch and must return a loss float.

### Progress output (inside `engine.py`)

The engine must print a training log to stdout. Silent training is not acceptable — the user needs to see that the system is working. Format:

```
[curriculumkit] Starting run — 2 stage(s)

Stage 1/2 — vision.handwriting.mnist
  Epoch  1/50 | loss: 0.8231 | val_accuracy: 0.7814
  Epoch  2/50 | loss: 0.4102 | val_accuracy: 0.8891
  Epoch  3/50 | loss: 0.2876 | val_accuracy: 0.9247  ✓ threshold met (0.92)
  Completed in 3 epochs.

Stage 2/2 — vision.handwriting.fashion
  Epoch  1/50 | loss: 0.9341 | val_accuracy: 0.6823
  ...
```

Use `print()` — no logging framework. The format should be human-readable at a glance. Epoch numbers are right-aligned to the width of `max_epochs` (e.g. `%3d` for max_epochs ≤ 999). The threshold-met line appends `✓ threshold met (X.XX)` on the same line as the epoch that crossed it.

### Evaluation (inside `engine.py`)

```python
def _evaluate(model, dataloader, metric: str) -> float:
    """Evaluate model on dataloader. Return scalar metric value."""
    ...
```

In v1, only `metric: "accuracy"` is supported. Raise `CurriculumConfigError` for unknown metrics. Future metrics are added here.

---

## `curriculum.run()` convenience function

In `core/__init__.py`:

```python
from core.engine import CurriculumEngine

_engine = CurriculumEngine()

def run(stages, model, **kwargs) -> list[StageResult]:
    return _engine.run(stages, model, **kwargs)
```

And in the top-level package `__init__.py` (create this):

```python
from core import run
from core.engine import CurriculumEngine
```

---

## Test Specification (`tests/test_engine.py`)

Use a minimal mock model (`torch.nn.Linear(784, 10)`) and mock dataloaders with synthetic tensors. Do not use real datasets.

Tests must cover:
1. Engine advances to next stage when validation accuracy meets `progression_threshold`
2. Engine advances to next stage after `max_epochs` even if threshold not met
3. Model weights carry forward: a parameter modified in stage N is present in stage N+1
4. `StageResult` contains `threshold_met=True` when threshold is met, `False` when max_epochs triggers
5. `metrics_history` has one entry per epoch, with correct structure
6. A stage that raises an exception produces a `CurriculumStageError` with stage ID and epoch
7. A checkpoint file is written after each completed stage
8. `load_checkpoint` restores model weights correctly
9. Unknown `metric` value in node spec raises `CurriculumConfigError`
10. `on_stage_complete` is called with `(model, stage_id, metrics_dict)` and its return value becomes the model for the next stage

---

## pyproject.toml additions

No new dependencies beyond Task 03. (torch is already listed.)

---

## Acceptance Criteria

- `python -m pytest tests/test_engine.py` passes (10/10 tests)
- `curriculum.run(["vision.handwriting.mnist"], model=simple_model, max_epochs=3)` runs without error using mock data
- Checkpoint files are created at the expected path after each stage
- Engine raises `CurriculumStageError` (not a bare exception) on stage failure

---

## Do Not

- Implement the callback interface beyond accepting the parameter and calling it if provided (full design is Task 06)
- Implement module.mix support (Task 07)
- Implement DAG traversal in the scheduler (reserve the interface, ship the linear implementation)
- Optimize the default training loop — correct and simple is the goal
- Make the engine import torch at module level — import inside functions so the import can be mocked in tests
