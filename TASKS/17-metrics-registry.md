# Task 17 — Metrics Registry Expansion

**Wave:** 2 (parallel-safe with Tasks 16 and 18)

**Depends on:** none

**Files you will touch:**

- `core/evaluation.py`
- `tests/test_evaluation.py`
- `docs/concepts/progression.md` or a new `docs/concepts/metrics.md`
- `docs/mkdocs.yml`

**Files you must NOT touch:** `core/engine.py`, `adapters/*`, anything
under `nodes/`.

---

## Context

`core/evaluation.py:METRIC_REGISTRY` ships exactly one metric:
`accuracy`. The schema permits any string in `evaluation.metric`, but
unknown names raise `CurriculumConfigError`. Result: no node can declare
`task: regression` or `top_k_accuracy` without code changes.

## Goals

1. Add a complete classification/regression metric set.
2. Make parameterised metrics work (`top_k_accuracy` with `k=5`).
3. Document `register_metric` for users.

## Required new metrics

Add to `METRIC_REGISTRY`:

- `top_k_accuracy` (parameterised — `k` defaults to 5)
- `f1_macro`
- `f1_micro`
- `precision_macro`
- `recall_macro`
- `mse` (mean squared error — for regression)
- `mae` (mean absolute error — for regression)
- `auroc` (binary; multi-class uses one-vs-rest)
- `iou` (binary IoU — placeholder for future segmentation; document
  what shape it expects)

Implementations should be pure-Python where reasonable, or use
`torch`/`torchmetrics`. Do **not** introduce a new dependency unless it
is already in `pyproject.toml`. Reuse `torch.nn.functional` and basic
counting where possible.

### Parameterised metrics

Currently `METRIC_REGISTRY[name]` is `Callable(predictions, targets)`.
Extend the contract:

- A metric callable may accept additional kwargs.
- Node JSON may pass them via `evaluation.metric_kwargs: {...}`.
- If `evaluation.metric_kwargs` is absent, kwargs default.

Example node fragment (do NOT add to any actual node here; this is
illustrative — node-expansion task 18 may use it):

```json
"evaluation": {
  "metric": "top_k_accuracy",
  "metric_kwargs": {"k": 5},
  "threshold": 0.95
}
```

Schema update in `nodes/schema.json`:

- Add optional `metric_kwargs: {"type": "object"}` inside `evaluation`.
- `additionalProperties: false` must still hold — explicitly permit
  `metric_kwargs`.

(Coordinate with Task 16 if both edit schema.json — see Conflict
handling below.)

### Regression task wiring

`Evaluator.evaluate()` currently does `output.argmax(dim=1)` on
predictions when `ndim > 1`. That breaks for regression. Add a guard:

- If `evaluation.metric` is in a regression set (`mse`, `mae`), do not
  argmax — pass raw predictions through.
- Codify the set as a constant `REGRESSION_METRICS` near the top of
  the file.

## Tests

Add to `tests/test_evaluation.py`:

- `top_k_accuracy` with `k=1` matches `accuracy` for the same inputs.
- `top_k_accuracy` with `k=3` is ≥ `top_k_accuracy` with `k=1`.
- `f1_macro` on a balanced 2-class problem equals expected value.
- `mse` of a constant-prediction model equals variance of targets
  (mathematical identity).
- `metric_kwargs` is plumbed: a node spec with `metric_kwargs: {"k": 3}`
  uses `k=3`.
- A metric that needs kwargs but gets none falls back to its declared
  default (no exception).
- Regression path: `mse` does not argmax the predictions.

Add to `tests/test_node_schema.py`:

- A node spec with `evaluation.metric_kwargs` validates.
- A node spec with `evaluation.unknown_field` fails (the schema is
  still `additionalProperties: false`).

Run: `pytest -x -q tests/test_evaluation.py tests/test_node_schema.py`.

## Docs

- New page `docs/concepts/metrics.md` — list every metric, its
  signature, what it returns, and whether it accepts kwargs. Document
  `curriculumkit.register_metric` for user-defined metrics.
- Link from `docs/mkdocs.yml` under Core Concepts.
- Add an entry to `docs/changelog.md`.

## Conflict handling

Task 16 and Task 18 also touch `nodes/schema.json`. **Always rebase
onto the current `main` before committing.** If the schema has changed
under you, redo your additive edits on top — they are all additive so
they should compose. Run `pytest -x -q tests/test_node_schema.py` to
confirm.

## Commit

```
Expand metric registry with classification + regression metrics

- Add top_k_accuracy, f1_macro/micro, precision_macro, recall_macro,
  mse, mae, auroc, iou
- evaluation.metric_kwargs in schema for parameterised metrics
- Regression path bypasses argmax in Evaluator
- New docs/concepts/metrics.md reference page
```
