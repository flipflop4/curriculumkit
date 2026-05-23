# Task 32 — Developmental Schema Extension

**Status:** ✅ complete
**Wave:** 0 (developmental harness substrate)
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Read `TASKS/HANDOFF-DEVELOPMENTAL-HARNESS.md` first.

## Goal

Extend `nodes/schema.json` with the developmental-node fields agreed in `PLANNING/developmental_curriculum_synthesis.md` (sections 4, 5, 6). All changes are **additive** — every existing node must still validate, and no required field is added.

This task adds *only* the schema. Subsequent tasks (38) enforce validity for nodes that opt in to `category: "developmental"`. Wave A and later add actual developmental nodes.

## Required Changes

### 1. `nodes/schema.json`

Add the following top-level **optional** properties:

- `loop` (enum): `"prediction"`, `"action"`, `"memory"`, `"metacognitive"`, `"social"`, `"norm"`, `"plasticity"`. Which developmental loop the node applies pressure to.
- `loop_step` (string, free-form): which step within the loop (e.g. `"surprise"`, `"encode"`, `"retrieve"`, `"abstain"`, `"repair"`). Free-form so contributors can refine without a schema bump.
- `knowledge_domain` (enum): `"lang_bytes"`, `"math_symbolic"`, `"vision_world"`, `"physics_intuitive"`, `"code"`, `"audio_world"`, `"procedural"`, `"world_facts"`, `"none"`. What content substrate the node builds.
- `induced_capability` (string): one-line description of what the node is supposed to construct internally. Free-form.
- `near_train` (array of node IDs): nodes that should be running concurrently or recently to scaffold this one.
- `far_transfer` (array of node IDs): nodes expected to improve as a side effect, without direct training. The transfer claim the node is making.
- `expected_curve` (object): see schema fragment below. Encodes the developmental trajectory we expect to see across checkpoints.
- `shortcut_risk` (string): one-line description of the cheap heuristic the model might learn instead of the induced capability.
- `regression_probe` (string, node ID): the held-out node that should be re-run to detect regression after this node trains.
- `introspection_required` (array of strings): which introspection capabilities the node needs from the model — values must match the protocol names defined in Task 33. Allowed values: `"predict_confidence"`, `"estimate_surprise"`, `"read_memory"`, `"write_memory"`, `"route_trace"`, `"expert_trace"`. Validation that the model actually provides these lives in Task 33 / 38, not here.
- `node_execution_type` (enum, default `"dataset"`): `"dataset"`, `"generator"`, `"environment"`, `"cohort"`. The four execution paths. Existing nodes default to `"dataset"` and need no change.

Also extend the existing `category` enum (line ~149) with one new value: `"developmental"`. Existing values stay unchanged.

`expected_curve` shape:

```json
"expected_curve": {
  "type": "object",
  "additionalProperties": false,
  "properties": {
    "metric": { "type": "string" },
    "shape": {
      "type": "string",
      "enum": [
        "monotonic_rise",
        "monotonic_rise_then_plateau",
        "u_shape",
        "inverted_u",
        "step_change",
        "noisy_rise"
      ]
    },
    "checkpoints": {
      "type": "array",
      "items": { "type": "integer", "minimum": 0 }
    }
  }
}
```

### 2. Verify existing nodes still validate

Run `curriculumkit-sdk validate <node>` on every shipped node under `nodes/`. None should fail. Add a unit test that loops over every `*.json` under `nodes/` and asserts validation passes.

### 3. Documentation

Update `docs/concepts/nodes.md`:

- Add a "Developmental nodes" section that lists each new field with one line of explanation.
- Note that the fields are optional, and the synthesis in `PLANNING/developmental_curriculum_synthesis.md` is the canonical reference for their meaning.
- Add the seven loops and nine knowledge domains as short tables.

### 4. ADR

Add `docs/adr/001-developmental-schema-axes.md`. Use this template:

```markdown
# ADR 001 — Two-axis Developmental Node Organization

## Context
[summary of why the schema needed extending — link the synthesis section]

## Decision
We organize developmental nodes along two orthogonal axes: `loop` (developmental pressure) and `knowledge_domain` (content substrate). All other developmental fields support measurement and transfer claims.

## Consequences
- Same content can be reused in different developmental roles.
- Schema validation can enforce developmental discipline (Task 38).
- A future third axis (e.g. embodiment level) would require an ADR superseding this one.

## Alternatives Considered
- Single `developmental_role` enum collapsing both axes — rejected, conflates content and pressure.
- Free-form tags — rejected, no validation, no enforcement.
```

## Tests

- `tests/test_schema_developmental.py` — load every shipped node, assert validation. Then construct a synthetic spec that exercises each new field and assert valid; assert invalid for bad enum values and bad `expected_curve.shape`.
- Existing `tests/test_*` must still pass.

## Commit Plan

1. `nodes/schema.json` extension + new test file.
2. `docs/concepts/nodes.md` and `docs/adr/001-developmental-schema-axes.md`.

Two commits. First message: `schema: add developmental node fields (loop, knowledge_domain, expected_curve, ...)`. Second: `docs: developmental schema concepts and ADR 001`.

## Done When

- New fields validate; existing nodes unchanged.
- `pytest -q` green.
- `mkdocs build --strict` green.
- ADR 001 exists.
