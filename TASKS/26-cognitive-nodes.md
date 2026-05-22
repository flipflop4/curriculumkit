# Task 26 — Synthetic Cognitive Nodes

**Status:** ⬜ pending
**Wave:** B
**Prerequisites:** Task 25 (taxonomy expansion).

## Goal

Add a family of curriculum nodes that exercise **cognitive abstraction**
without downloading any datasets. All adapters in this task generate
data procedurally so contributors can develop and CI can run without
internet access.

Nodes covered:

- `cognitive.arithmetic.basic` — integer addition/subtraction in a
  tokenized form. Modality `symbolic`, task `classification` (predict
  result digit) or `sequence_recall` for the tokenized form. Pick the
  cleanest formulation that fits the existing trainer loop.
- `cognitive.logic.boolean` — short boolean formulas → truth value.
  Modality `symbolic`, task `classification` (binary).
- `memory.nback.v1` — N-back working-memory test. Modality `memory`,
  task `sequence_recall`.
- `memory.delayed_recall.v1` — delayed recall over a fixed-length
  sequence. Modality `memory`, task `sequence_recall`.
- `meta.fewshot.omniglot.v1` — N-way k-shot episodes constructed from
  the existing Omniglot adapter. Modality `meta`, task `few_shot`.

## Required Changes

### 1. New adapter file `adapters/synthetic_adapter.py`

Provide four real adapter classes (no stubs):

- `SyntheticArithmeticAdapter` — generates `(a, b, op)` triples; output
  is the integer result. Use a deterministic PRNG seeded with
  `(seed, split, index)` so train/val/test are reproducible and
  non-overlapping. Configurable via `node_spec.generator`:
  ```json
  "generator": {"max_value": 99, "ops": ["+", "-"], "train_size": 20000, "val_size": 4000}
  ```
- `BooleanLogicAdapter` — generates short formulas in
  `{a, b, c, AND, OR, NOT, XOR}`; predict truth value.
- `NBackAdapter` — emits sequences of tokens; target is whether the
  current token equals the token N positions back.
- `DelayedRecallAdapter` — shows a cue token, then a delay of D
  distractors, then asks "what was the cue?".
- `FewShotEpisodeAdapter` — wraps an existing dataset adapter (default
  Omniglot) and emits episodes of shape
  `{support_x, support_y, query_x, query_y}`. For trainer compatibility,
  yield the standard `observation/target` keys where `observation` is a
  flattened tensor `[support; query]` and `target` is the query label;
  put episode metadata in `metadata`.

All adapters subclass `BaseAdapter` and implement
`get_dataset / get_dataloader / get_sample`. `cleanup()` is a no-op
(nothing on disk).

### 2. `adapters/registry.py`

Register adapter keys:

- `synthetic.arithmetic`
- `synthetic.boolean_logic`
- `synthetic.nback`
- `synthetic.delayed_recall`
- `synthetic.fewshot_omniglot`

### 3. New nodes

Place each as a separate JSON file under `nodes/<modality>/`:

- `nodes/symbolic/arithmetic.basic.json`
- `nodes/symbolic/logic.boolean.json`
- `nodes/memory/nback.v1.json`
- `nodes/memory/delayed_recall.v1.json`
- `nodes/meta/fewshot.omniglot.v1.json`

Each must include `category`, `phase`, and `pressures` where applicable
(the memory and meta nodes carry `"pressures": ["compression"]` and
`["interference"]` respectively if that fits the spec — judgement call).

### 4. Trainer compatibility

The default trainer expects `observation` tensor + `target` int. Every
new adapter must produce that shape. For meta-learning episodes,
`observation` should be a single tensor (concat of support+query); the
model is responsible for episode handling. If a node fundamentally
cannot fit the default trainer (e.g. needs custom loss), document a
`trainer=` example in the node's docstring/comment.

### 5. SDK

`sdk list-nodes` should pick the new nodes up automatically (registry
walks `nodes/`). Add the new modalities to `sdk doctor`'s informational
output if it groups by modality.

### 6. Tests

`tests/test_synthetic_adapter.py`:

- Reproducibility: same seed → identical first sample.
- Train/val/test indices do not overlap.
- One epoch trains end-to-end via the engine on a tiny model (smoke
  test using cpu device, ~50 samples, 1 epoch).
- `curriculumkit.run(["cognitive.arithmetic.basic"], model, ...)` runs
  to completion.

### 7. Docs

- Regenerate node docs (`scripts/generate_node_docs.py`).
- Add a "Cognitive nodes" subsection to `docs/concepts/nodes.md`.

## Acceptance

```bash
.venv/bin/python -m pytest -q tests/test_synthetic_adapter.py
.venv/bin/python -m pytest -q tests/
.venv/bin/python -m ruff check adapters core curriculumkit sdk tests scripts
.venv/bin/python scripts/generate_node_docs.py
.venv/bin/mkdocs build --strict -f docs/mkdocs.yml
```

No downloads should occur for any of these tests.
