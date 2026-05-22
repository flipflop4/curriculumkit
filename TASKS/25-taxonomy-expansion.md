# Task 25 — Taxonomy & Schema Expansion

**Status:** ⬜ pending
**Wave:** A (foundational; blocks 26–30)
**Prerequisites:** Tasks 01–24 complete.

## Goal

Broaden the curriculum-node taxonomy so the schema can represent the
developmental substrate proposed in
`PLANNING/curriculum_kit_enhancements.md` — perceptual, motor/action,
cognitive abstraction, structural-stress, social, and self-modification
families. All changes are **additive**; existing nodes must keep validating
unchanged.

## Required Changes

### 1. `nodes/schema.json`

- Extend `modality` enum to include the new values:
  `"symbolic"`, `"memory"`, `"multimodal"`, `"tooluse"`, `"meta"`,
  `"structural"`, `"social"`. Keep existing values
  (`vision`, `text`, `audio`, `agent`).
- Extend `task` enum with `"sequence_recall"`, `"few_shot"`,
  `"tool_use"`, `"alignment"`, `"interactive"`. Existing values stay.
- Add optional top-level properties:
  - `category` (string enum): one of
    `"perceptual"`, `"motor"`, `"cognitive"`, `"structural"`,
    `"social"`, `"self_modification"`. Optional, for taxonomy grouping.
  - `phase` (integer 1–6): developmental phase per the planning doc
    (1 perceptual foundations … 6 adaptive expansion). Optional.
  - `pressures` (array of strings, no enum — free-form labels like
    `"interference"`, `"compression"`, `"novelty"`,
    `"sparse_compute"`). Optional, for structural-stress nodes.
- `requires_competencies` and `grants_competencies` already exist; make
  them optional everywhere (they already are — keep that).
- Do NOT remove or rename any existing fields.

### 2. `core/node_loader.py`

No code change should be needed beyond accepting the new schema. Verify
`Draft7Validator` still passes for every shipped node.

### 3. `core/mix.py`

Update `MixNode.to_node_spec()` so mix nodes carry the same
`category`/`phase`/`pressures` fields if all source specs agree on them
(majority rule: if all sources share a value, propagate it; otherwise
omit). Backward-compatible default: omit.

### 4. Backfill shipped nodes (light touch)

Add the optional fields where the value is unambiguous. Conservative
rule: only set values that are obvious from the node itself.

- All `nodes/vision/*.json`: `"category": "perceptual"`, `"phase": 1`.
- All `nodes/text/*.json`: `"category": "cognitive"`, `"phase": 4`.
- All `nodes/audio/*.json`: `"category": "perceptual"`, `"phase": 1`.
- All `nodes/agent/*.json`: `"category": "motor"`, `"phase": 3`.
- Do not invent `pressures`; leave it absent.
- Use `python scripts/generate_node_docs.py` after backfilling.

### 5. SDK

`sdk/validate.py` (or wherever validation is implemented) — no logic
change, but make sure `sdk list-nodes` and `sdk doctor` still work and
surface the new fields when present. Update `sdk new-node` to accept
`--category`, `--phase`, `--pressure` (repeatable). Update
`docs/contributing/sdk-cli.md`.

### 6. Docs

- `docs/concepts/nodes.md`: add a "Taxonomy" section that lists the six
  categories and six phases with one-line descriptions. Link to the
  planning doc.
- `docs/concepts/versioning.md`: note that adding optional fields is
  additive and does not require a node version bump.

## Tests

- `tests/test_node_loader.py`: add tests asserting that all new modality
  values validate, that the new optional fields validate when present,
  and that absent fields still validate. Re-run existing tests
  unchanged.
- `tests/test_mix.py`: add a case where two source nodes share
  `category` and `phase` and the mix node propagates them.

## Acceptance

```bash
.venv/bin/python -m pytest -q tests/
.venv/bin/python -m ruff check adapters core curriculumkit sdk tests scripts
.venv/bin/python scripts/generate_node_docs.py
.venv/bin/mkdocs build --strict -f docs/mkdocs.yml
```

All must pass with no behaviour change for existing nodes/runs.

## Out of Scope (later tasks pick up)

- New nodes that use the new modalities (Task 26+).
- Engine support for interleaving/spirals (Task 27).
- Consolidation callbacks (Task 28).
