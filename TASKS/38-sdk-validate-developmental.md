# Task 38 — SDK Validate Enforces Developmental Discipline

**Status:** ✅ complete
**Wave:** 0
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Task 32 complete. Read `TASKS/HANDOFF-DEVELOPMENTAL-HARNESS.md`.

## Goal

Make `curriculumkit-sdk validate <node>` enforce the developmental-node discipline from `developmental_curriculum_synthesis.md` §4. Locked decision 5 in §8.

Without enforcement, nodes will accrete in `nodes/` with `category: "developmental"` but no `expected_curve`, `shortcut_risk`, or `regression_probe` — the exact failure mode the review warned about ("a large catalog of interesting benchmarks").

## Required Changes

### 1. `sdk/validate.py`

Extend the validator with a second pass that runs *after* JSON-schema validation. For nodes where `category == "developmental"`:

- Required fields (beyond what JSON-schema already requires):
  - `loop`
  - `knowledge_domain`
  - `induced_capability` (non-empty string)
  - `expected_curve` (object, with `metric` and `shape` set)
  - `shortcut_risk` (non-empty string)
  - `regression_probe` (node ID — should resolve to an existing node; warning, not error, if it doesn't, because the regression probe may be drafted concurrently)
  - At least one of `near_train` or `far_transfer` non-empty.
- `introspection_required` values must all be in the protocol name set from Task 33 (`predict_confidence`, `estimate_surprise`, `read_memory`, `write_memory`, `route_trace`, `expert_trace`).

For nodes where `category != "developmental"`, the second pass is a no-op (so existing nodes are unaffected).

### 2. Error formatting

Reuse the existing validator error format. Emit one error per missing/invalid field, not a single combined message. Include the node ID and field name in each error.

### 3. `sdk new-node` flags

Add to the existing `new-node` command:

- `--developmental` — when set, scaffolds a node with `category: "developmental"` and stub values for all required developmental fields, with TODO comments. Makes it easy to start a Wave B+ node correctly.
- `--loop <name>` — sets `loop` directly.
- `--knowledge-domain <name>` — sets `knowledge_domain` directly.

### 4. `sdk doctor`

Add a new check: "developmental discipline". Runs the developmental-validate pass over every node under `nodes/` and reports any errors. Surfaces in `sdk doctor` output even if `validate` hasn't been called explicitly.

### 5. Documentation

- Update `docs/contributing/sdk-cli.md`: document the new flags, the developmental-validate pass, and the doctor check.
- Update `docs/concepts/nodes.md` (which Task 32 already touched): a "Validation" subsection that lists what `curriculumkit-sdk validate` enforces for developmental nodes.
- ADR not required (this is mechanical enforcement of decisions already made in ADRs 001 and 002).

## Tests

- `tests/test_sdk_validate_developmental.py`:
  - A minimal developmental-node JSON missing `expected_curve` — assert validate fails with a clear message naming the field.
  - A developmental-node JSON with `introspection_required: ["nonsense"]` — assert validate fails.
  - A developmental-node JSON with `regression_probe` pointing at a non-existent node — assert validate emits a *warning* (not an error).
  - A non-developmental node missing developmental fields — assert validate passes (the pass is opt-in).
  - `sdk new-node --developmental --loop prediction --knowledge-domain vision_world` produces a JSON that itself passes validate.

## Commit Plan

1. Validator extension + `new-node` flags + tests.
2. `sdk doctor` check + docs.

## Done When

- `validate` enforces all listed requirements on developmental nodes.
- `validate` is a no-op for non-developmental nodes.
- `new-node --developmental` produces a valid scaffold.
- `doctor` includes the developmental discipline check.
- All existing SDK tests pass unchanged.
