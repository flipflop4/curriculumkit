# Task 34 — Persistent Training-State Object

**Status:** ✅ complete
**Wave:** 0
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Read `TASKS/HANDOFF-DEVELOPMENTAL-HARNESS.md`.

## Goal

Promote the formal training-state object from the post-MVP roadmap to Wave 0 (locked decision 2 in `developmental_curriculum_synthesis.md` §8). Persistent memory nodes (Wave C) and `social.pedagogy.*` cohort nodes (Wave D) require state that survives across runs. Today the engine only carries weights forward inside a single `run()` call.

This task adds the **container, the on-disk format, and the engine read/write hooks**. It does NOT add any actual memory store implementation — that's Wave C.

## Required Changes

### 1. New file: `core/training_state.py`

```python
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json

STATE_SCHEMA_VERSION = "1.0.0"

@dataclass
class TrainingState:
    """The full state carried across stages and runs.

    Versioned and JSON-round-trippable for everything except model and
    optimizer (which use torch.save sidecar files referenced by path).
    """
    run_id: str
    schema_version: str = STATE_SCHEMA_VERSION

    # Sidecar paths (relative to the state directory). Each is optional.
    model_path: str | None = None
    optimizer_path: str | None = None
    replay_buffer_path: str | None = None
    memory_store_path: str | None = None

    # Structured metadata (lives inline).
    completed_stages: list[str] = field(default_factory=list)
    stage_metrics: dict[str, dict] = field(default_factory=dict)
    capabilities_at_last_stage: list[str] = field(default_factory=list)
    custom: dict[str, Any] = field(default_factory=dict)

    def save(self, directory: Path) -> None: ...
    @classmethod
    def load(cls, directory: Path) -> "TrainingState": ...
```

Implementation rules:

- `save()` writes `state.json` (everything except sidecars) and leaves sidecar files alone — the engine is responsible for writing model/optimizer/etc. into the paths the state references.
- `load()` validates `schema_version`; raise `StateVersionError` (defined in same file) if mismatch. No silent migration.
- `custom` is a freeform dict for user-managed state from callbacks. Documented as "we don't validate this; if you put a tensor in here we will fail to JSON-serialize."

### 2. Engine integration in `core/engine.py`

- `CurriculumEngine.run()` accepts `state: TrainingState | None = None`.
- If `state is None`, construct a fresh one with a generated `run_id`.
- Before each stage, the state is *available* but not yet read from. After each stage, append the stage ID to `completed_stages`, store metrics, store `capabilities(model)` (Task 33).
- The callback signature in `core/__init__.py` is extended: a callback may return either a model (legacy) or a `{"model": ..., "state": ...}` dict. The state-dict path was reserved in the original platform plan (`callback may return ... a state dict`). This task formalises it.
- On run completion, `state.save(<checkpoint_dir>/state/)` runs unconditionally.
- `resume_from=<run_id>` loads the state and uses `completed_stages` to skip already-finished stages.

**No silent breakage of existing behaviour.** Tests `test_engine.py` and `test_integration.py` must still pass without modification. If the user does not pass `state=`, behaviour is identical to before, except a `state/state.json` file is now written into the checkpoint directory.

### 3. Documentation

- New page: `docs/concepts/training-state.md`. Walk through the state lifecycle. Include a worked example of a callback that uses `custom` to track a replay buffer.
- Update `docs/concepts/engine.md`: note the new optional `state=` parameter, the new callback return shape, and that state is persisted to `<checkpoint_dir>/state/`.
- `docs/adr/003-persistent-training-state.md` covering: why a dataclass not a class hierarchy, why JSON + sidecars rather than pickle, why no silent migration, why `custom` is opaque.

## Tests

- `tests/test_training_state.py`:
  - Round-trip a `TrainingState` through save/load.
  - Schema-version mismatch raises `StateVersionError`.
  - Engine run with `state=None` writes a state file with the expected fields.
  - Engine run with `resume_from=<run_id>` skips completed stages.
  - Callback returning `{"model": ..., "state": ...}` is honoured.

## Commit Plan

1. `core/training_state.py` + tests for state alone.
2. Engine integration + integration tests + callback dict path.
3. Docs + ADR 003.

## Done When

- `TrainingState` round-trips cleanly.
- Engine writes state on every run, even when caller passed nothing.
- Resume from a prior run picks up at the right stage.
- ADR 003 exists.
- All existing tests pass unchanged.
