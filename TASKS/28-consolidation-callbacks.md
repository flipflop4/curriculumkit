# Task 28 — Consolidation Callback Library

**Status:** ⬜ pending
**Wave:** D
**Prerequisites:** Task 25.

## Goal

Provide a real (non-stub) library of consolidation callbacks the user
can plug into `on_stage_complete`, `on_epoch_end`, or
`on_run_complete`. These callbacks live in the curriculum layer — they
operate on the model and the data the engine already exposes, without
the engine taking a position on model internals.

**No stubs:** every callback must do something observable end-to-end
with a real PyTorch module. Where a callback genuinely requires model
shape the curriculum doesn't know (e.g. expert routing), it must
introspect the model and **raise an informative error** when the model
lacks the required structure — never silently no-op.

## Required Changes

### 1. New module `core/consolidation.py`

Implement these callable factories. Each returns a callback compatible
with one of the existing hook signatures.

```python
def replay_memory(buffer_size: int = 1024, p_replay: float = 0.1) -> Callback:
    """on_epoch_end callback. Keeps a reservoir-sampled buffer of
    (observation, target) tuples from past stages and, with probability
    p_replay per batch, draws from the buffer and runs an extra
    backward/step. Real implementation: reservoir sampling, hooked to
    the optimizer the engine built for the stage."""

def sleep_phase(epochs: int = 1, lr_scale: float = 0.1) -> Callback:
    """on_stage_complete callback. Runs an offline self-distillation
    pass: freezes a copy of the model as teacher, fine-tunes the
    student with KL on the buffered samples for `epochs` epochs at
    `lr * lr_scale`. Requires `replay_memory` upstream to populate the
    buffer; raises if buffer empty."""

def freeze_module(pattern: str) -> Callback:
    """on_stage_complete callback. Freezes parameters whose qualified
    name matches the regex `pattern`. Returns model unchanged but with
    requires_grad=False on matched params. Raises if pattern matches
    nothing."""

def prune_unused(amount: float = 0.1, module_types=(nn.Linear, nn.Conv2d)) -> Callback:
    """on_stage_complete callback. Applies torch.nn.utils.prune
    l1_unstructured to layers of the given types at the given amount,
    then `remove`s the reparametrization so the pruning is permanent.
    Real op, observable as zeroed weights."""

def evaluate_routing_entropy() -> Callback:
    """on_stage_complete callback. Walks model modules looking for
    attributes named `routing_logits` or modules subclassing a class
    named `MoE`/`Router` (duck-typed). Computes Shannon entropy of the
    averaged routing distribution and stores it in
    `model._curriculum_routing_entropy`. Raises CallbackError if no
    such module is found."""
```

Implementation requirements:

- All callbacks accept the standard engine callback signature
  `(model, stage_id, metrics)` / `(model, stage_id, epoch, metrics)`
  and return `model` (or a `{"model": model, ...}` dict).
- A shared `_ReplayBuffer` class (reservoir sampling, fixed capacity)
  lives in this module. `replay_memory` and `sleep_phase` use the same
  buffer keyed by the engine's `run_id` — stored on the model as
  `model._curriculum_replay_buffer` so it survives between callbacks.
- `sleep_phase` builds a deep-copy of the model as the teacher; uses
  `torch.no_grad()` on the teacher; KL with
  `F.kl_div(student_log_softmax, teacher_softmax, reduction='batchmean')`.

### 2. Public surface

Export from `core/__init__.py` and `curriculumkit/__init__.py`:

```python
from curriculumkit.consolidation import (
    replay_memory,
    sleep_phase,
    freeze_module,
    prune_unused,
    evaluate_routing_entropy,
)
```

(Prefer a sub-namespace `curriculumkit.consolidation` for
discoverability; re-export from the package root for convenience.)

### 3. Tests

`tests/test_consolidation.py`:

- `replay_memory` populates the buffer and runs replay batches; verify
  buffer size cap and that gradient updates actually occur.
- `sleep_phase` reduces KL between student and teacher snapshot on a
  small MLP; verify with a deterministic seed.
- `freeze_module("backbone\\..*")` toggles `requires_grad` correctly
  and raises on a non-matching pattern.
- `prune_unused(amount=0.5)` zeros ~50% of weights in target layers;
  inspect with `(weight == 0).float().mean()`.
- `evaluate_routing_entropy()` on a tiny model with a fake `MoE`
  module returns a finite float; raises on a model without one.

All tests run on CPU with tiny models.

### 4. Docs

New page `docs/concepts/consolidation.md` covering:

- What each callback does, when to use it.
- Code samples wiring them into `curriculumkit.run()`.
- The "sleep phase" idea from the planning doc.

Add the page to `docs/mkdocs.yml` nav. Cross-link from
`docs/concepts/callback.md`.

### 5. SDK

No CLI change required, but `sdk doctor` should report whether the
consolidation module imports cleanly.

## Acceptance

```bash
.venv/bin/python -m pytest -q tests/test_consolidation.py
.venv/bin/python -m pytest -q tests/
.venv/bin/python -m ruff check adapters core curriculumkit sdk tests scripts
.venv/bin/mkdocs build --strict -f docs/mkdocs.yml
```

## Non-Goals

- Spawning new experts / architecture mutation — out of scope for the
  curriculum layer.
- MoE training policy — `evaluate_routing_entropy` only *reads*.
