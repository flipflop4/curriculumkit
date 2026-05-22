# Task 22 — Mix API and Prerequisite Enforcement

**Wave:** 4 (sequential after Wave 3)

**Files you will touch:**

- `core/mix.py`
- `core/engine.py` (for `strict_prerequisites` and warn logic)
- `core/__init__.py`, `curriculumkit/__init__.py` (re-exports)
- `tests/test_mix.py`
- New `tests/test_prerequisites.py`
- `docs/concepts/mix.md`
- `docs/concepts/nodes.md` (prereq behaviour)
- `docs/changelog.md`

**Files you must NOT touch:** `adapters/*`, `nodes/*` (except as needed
for tests), `core/evaluation.py`.

---

## Context

`MixNode.sampling_weights` exists as a field but is never read for
actual sampling — Task 15 made `MixDataset` use cumulative offsets for
indexing, but indexing is uniform by default. The public `mix()`
function has no `weights=` parameter. Threshold derivation is
hard-coded to `min(...)`.

Separately, every node has a `prerequisites` list, but the engine
does nothing with it. We want at minimum a warning, and an opt-in
strict mode.

## What to add

### 1. Weighted sampling in MixDataset

Make `sampling_weights` actually weight per-sample selection.

Approach: switch `MixDataset` from index-into-concatenation to a
sampler that draws by source weight, then picks a uniform sample
within that source.

Concretely:

- `MixDataset.__len__` returns the *effective* length, which can be
  `sum(len(d) for d in datasets)` (today's behaviour) — keep it.
- `MixDataset.__getitem__(idx)`: use a deterministic-per-index draw —
  generate the source-index from `idx` using
  `numpy.random.default_rng(seed_from_idx).choice(n_sources, p=weights)`
  or an equivalent torch generator-based approach. This keeps mapping
  reproducible across runs given a seed.
- Document the trade-off: with weights, `__getitem__(i)` no longer
  maps to a fixed source/sample as before. Make this explicit in the
  docstring.

If you find a cleaner approach using a `WeightedRandomSampler` and a
fresh outer dataset wrapper, do that — the goal is "weights have an
observable effect on sample distribution."

### 2. `curriculum.mix()` accepts `weights=` and `threshold=`

```python
curriculum.mix(
    "vision.handwriting.mnist",
    "vision.handwriting.fashion",
    weights=[0.7, 0.3],          # default: uniform
    threshold="min",              # "min" | "max" | "mean" | float
)
```

Validation:

- `weights` length must match number of sources; values >= 0; sum > 0;
  normalise internally.
- `threshold` must be a recognised string or a float in (0, 1].

`MixNode.to_node_spec` uses the resolved threshold rather than
hard-coded `min`.

### 3. Prerequisite warnings

Default behaviour: for every stage that has `prerequisites`, check
whether each prerequisite ID appears earlier in the `stages` list.
If not, emit a clear warning via `warnings.warn` (or stdout — match
the rest of the engine's print style; use stdout with a
`[curriculumkit]` prefix for consistency).

Skip warnings for mix nodes (their prerequisites are the source
nodes which are already validated when constructing the mix).

### 4. `strict_prerequisites` engine param

`strict_prerequisites: bool = False`

If True, the same check raises `CurriculumConfigError` instead of
warning.

## Tests

In `tests/test_mix.py`:

- `mix(..., weights=[0.7, 0.3])` produces a `MixNode` with normalised
  weights `[0.7, 0.3]` (already-normalised case).
- `mix(..., weights=[7, 3])` normalises to `[0.7, 0.3]`.
- `mix(..., weights=[7, 0, 3])` errors only if zero is invalid; allow
  zero (skip-this-source) for now — assert that's tolerated.
- `mix(..., weights=[1, 2, 3])` against two sources raises
  `CurriculumConfigError`.
- `mix(..., threshold="max")` produces a node spec with the max source
  threshold.
- `mix(..., threshold=0.7)` uses the literal value.
- `mix(..., threshold="bogus")` raises.
- Weighted sampling has an observable effect on source distribution:
  build a `MixDataset` with weights `[0.9, 0.1]`, sample N items,
  verify the source frequencies are within tolerance of expected.

In `tests/test_prerequisites.py`:

- A stage list missing a prerequisite emits a warning by default.
- `strict_prerequisites=True` on the same input raises.
- A correctly ordered list emits no warning.
- A mix stage does not trigger a prerequisite warning for its
  internal source nodes.

Run: `pytest -x -q`.

## Docs

- Update `docs/concepts/mix.md` with the new `weights=` and
  `threshold=` parameters.
- Update `docs/concepts/nodes.md` to explain the new prerequisite
  warning behaviour and `strict_prerequisites` toggle.
- Changelog entry.

## Commit

```
Mix weights/threshold public API + prerequisite warnings

- curriculum.mix(*ids, weights=..., threshold="min"|"max"|"mean"|float)
- MixDataset now samples according to weights (observable effect)
- Engine warns when a stage's prerequisite is absent from the run;
  strict_prerequisites=True turns warnings into errors
- Mix stages do not trigger prereq warnings for source nodes
```
