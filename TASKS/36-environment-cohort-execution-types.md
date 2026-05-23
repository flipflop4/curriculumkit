# Task 36 — Environment and Cohort Execution Types (Stubs)

**Status:** ✅ complete
**Wave:** 0
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Tasks 32, 35 complete. Read `TASKS/HANDOFF-DEVELOPMENTAL-HARNESS.md`.

## Goal

Add the `node_execution_type` dispatch to the engine so future `environment` and `cohort` nodes can plug in without API churn. This is locked decision 4 from the synthesis (§8). **No environments are implemented and no cohorts are run** — only the dispatch path and stub adapters that raise a clear `NotImplementedError` with guidance.

Wave B / D will populate real implementations.

## Required Changes

### 1. `core/node_loader.py`

When loading a node, read the `node_execution_type` field (default `"dataset"` — Task 32 added the schema entry). Route to the corresponding executor:

- `"dataset"` → existing dataloader path.
- `"generator"` → existing generator path (already supported through `generator: {...}`; this just makes the routing explicit).
- `"environment"` → new path. Calls into `adapters/environment_adapter.py` (stub).
- `"cohort"` → new path. Calls into `adapters/cohort_adapter.py` (stub).

### 2. Stub adapters

`adapters/environment_adapter.py`:

```python
from .base import BaseAdapter

class EnvironmentAdapter(BaseAdapter):
    """Stub. Real environment dispatch lands in Wave B+ tasks.

    A real environment node will provide:
      - reset() -> observation
      - step(action) -> (observation, reward, done, info)
      - close()
    For now this class only documents the contract.
    """

    def get_dataloader(self, *args, **kwargs):
        raise NotImplementedError(
            "Environment-execution nodes are not yet implemented. "
            "This is a Wave 0 stub. See TASKS/36-environment-cohort-execution-types.md "
            "and the synthesis doc §6 for the roadmap."
        )
```

`adapters/cohort_adapter.py`: same shape, for multi-agent cohort dispatch. Document that a cohort adapter must accept a model factory (Task 35) and produce N instances.

Register both in `adapters/registry.py` under sentinel keys (`"_stub.environment"`, `"_stub.cohort"`) so a node that sets `node_execution_type` without a real adapter raises a comprehensible error rather than a registry KeyError.

### 3. Engine wiring

`CurriculumEngine.run()` reads the execution type during node loading. If the type is `environment` or `cohort` and no concrete adapter has been registered, raise `NodeExecutionTypeNotImplementedError` (new class in `core/errors.py`) at *load* time, not at first batch. The error must name the node and the execution type.

### 4. Schema cross-validation

In whatever currently validates `nodes/schema.json` consumers, add: if `node_execution_type` is `"cohort"`, the node must also declare `requires_model_factory: true` (we'll add this as a free-form bool, not enum'd in the schema — keep it minimal). The model-factory signature from Task 35 already exists; this just signals to the engine that the callable form is required.

### 5. Documentation

- Update `docs/concepts/nodes.md`: short table of the four execution types with one-line semantics.
- New page: `docs/concepts/execution-types.md`. Document the dispatch order, the stub behaviour, what a Wave B+ task would need to do to wire a real environment.
- `docs/adr/005-execution-type-dispatch.md`: why a single dispatch field rather than separate node classes; why stubs raise rather than silently fall back to dataset path.

## Tests

- `tests/test_execution_types.py`:
  - Load every shipped node — none specify `environment` or `cohort`; default routing is `dataset`. Assert no regressions.
  - Synthesise a tiny `environment` node spec; assert engine raises `NodeExecutionTypeNotImplementedError` at load with a message naming the node.
  - Same for `cohort`.

## Commit Plan

1. Schema dispatch in engine + stub adapters + tests.
2. Docs + ADR 005.

## Done When

- Engine routes by `node_execution_type` cleanly.
- Stubs raise descriptive errors.
- No existing test changes required.
- ADR 005 exists.
