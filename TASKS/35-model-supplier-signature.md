# Task 35 — Model-Supplier Signature for Cohort Curricula

**Status:** ✅ complete
**Wave:** 0
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Read `TASKS/HANDOFF-DEVELOPMENTAL-HARNESS.md`.

## Goal

Open the `curriculumkit.run()` signature so the engine accepts either a model instance (existing behaviour) or a callable model factory (new). This is locked decision 3 from `developmental_curriculum_synthesis.md` §8 — it makes cohort/multi-model curricula possible later without an API break.

No cohort behaviour is added in this task; the dispatch for `node_execution_type: "cohort"` lives in Task 36. Here we just widen the parameter type and keep all existing usage intact.

## Required Changes

### 1. `core/engine.py` (or wherever `run()` is defined)

Type widen:

```python
ModelOrFactory = nn.Module | Callable[[], nn.Module]

def run(
    stages: list[str | MixNode | ...],
    model: ModelOrFactory,
    ...,
    state: TrainingState | None = None,  # from Task 34
) -> ...:
```

Behaviour:

- If `model` is a `nn.Module` (or duck-typed equivalent), behaviour is unchanged from today.
- If `model` is callable, the engine invokes it lazily at first stage start to obtain the working model. The factory may be called more than once in a future cohort context; that contract is documented but the current single-model engine only calls it once.
- A factory is also useful in `resume_from` flows: callers can pass a factory rather than reconstructing the model themselves.

### 2. Public re-export

`curriculumkit/__init__.py` — no signature change. The type narrows at runtime via `callable()` / `isinstance(model, nn.Module)`. Docstring updated to describe both forms.

### 3. Documentation

- Update `docs/concepts/engine.md`: a short "Model factories" subsection. Example:

  ```python
  curriculum.run(
      stages=[...],
      model=lambda: MyTinyTransformer(layers=4),
  )
  ```

- `docs/adr/004-model-supplier-signature.md`: why widen the signature now even though only one model is supported; why a factory rather than a config object; why we don't change the callback signature in this task.

## Tests

- `tests/test_model_factory.py`:
  - Run a tiny stage with a `nn.Module` directly — assert weights persist across stages, behaviour unchanged.
  - Run with a factory that produces a model of the same architecture — assert the factory is called exactly once and that subsequent stages reuse the same instance.
  - Run with a factory that raises — assert the error surfaces clearly with stage context.

Existing tests should be untouched.

## Commit Plan

1. Signature widening + factory dispatch in engine + tests.
2. Docs + ADR 004.

Two commits.

## Done When

- `model=` accepts both forms.
- Factory is called lazily exactly once.
- Existing tests pass with no modification.
- ADR 004 exists.
- `mkdocs build --strict` clean.
