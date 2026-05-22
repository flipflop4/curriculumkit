# Task 27 — Structural-Stress Scheduling

**Status:** ⬜ pending
**Wave:** C
**Prerequisites:** Task 25 (taxonomy expansion).

## Goal

Introduce two new sequencing primitives that shape curriculum structure
beyond the linear list passed to `curriculum.run()`:

1. **Interleaving** — alternate between two or more nodes within a
   single sequence, biasing toward catastrophic-forgetting stress.
2. **Spirals** — periodic revisitation of earlier nodes after later
   ones complete, supporting consolidation per the planning doc.

Plus a real OOD/novelty knob on existing adapters.

## Required Changes

### 1. `core/scheduler.py`

Replace the trivial `StageScheduler` with one that also accepts
structured stage objects in addition to bare IDs. The accepted inputs
become any of:

- `str` (existing): node id, possibly `==`-pinned.
- `MixNode` (existing).
- `InterleaveStage` (new): cycles through children N times.
- `SpiralStage` (new): emits `[A, B, ..., revisit_of_A, ...]` per
  `period`.

Existing `StageScheduler(stages)` callers continue to work. Iteration
flattens these structured stages into the linear sequence the engine
already consumes — engine code stays untouched.

### 2. New public API in `core/scheduler.py`

```python
def interleave(*stages, cycles: int = 2) -> InterleaveStage: ...
def spiral(*stages, period: int = 1, revisits: int = 1) -> SpiralStage: ...
```

Export from `core/__init__.py` and `curriculumkit/__init__.py`.

### 3. Novelty / OOD support

Add an optional `holdout_filter` parameter to adapters that wraps the
dataset. Implementation: a small helper in `adapters/base.py` that
filters out classes whose label index appears in
`node_spec.get("holdout_classes", [])`. For OOD evaluation, a node
declares `holdout_classes` and the adapter produces train without those
classes but val *with* them — the metric will then reflect OOD
performance.

Add at least one node demonstrating this:

- `nodes/structural/novelty.cifar10_holdout.v1.json` with
  `pressures: ["novelty"]`, `holdout_classes: [8, 9]`,
  `dataset_adapter: torchvision.cifar10`. Modality `structural`,
  category `structural`, phase 6.

### 4. Tests

`tests/test_scheduler.py`:

- `interleave("a", "b", cycles=3)` flattens to
  `["a", "b", "a", "b", "a", "b"]`.
- `spiral("a", "b", "c", period=1, revisits=1)` flattens to
  `["a", "b", "c", "a", "b", "c"]`.
- Nested: `spiral(interleave("a", "b"), "c", revisits=1)` works.
- Existing `StageScheduler([str, MixNode])` cases unchanged.

`tests/test_novelty.py`:

- Build a synthetic dataset with 10 classes, hold out `[8, 9]`, and
  assert train labels never include 8 or 9 while val does.

### 5. Docs

- Update `docs/concepts/progression.md` with an
  "Interleaving and spirals" section and code examples.
- Add a "Novelty / OOD" subsection to `docs/concepts/nodes.md`.

## Acceptance

```bash
.venv/bin/python -m pytest -q tests/test_scheduler.py tests/test_novelty.py
.venv/bin/python -m pytest -q tests/
.venv/bin/python -m ruff check adapters core curriculumkit sdk tests scripts
.venv/bin/mkdocs build --strict -f docs/mkdocs.yml
```

## Compatibility

`curriculum.run(["a", "b"], model)` must produce byte-identical
behaviour to today. The new primitives are purely additive.
