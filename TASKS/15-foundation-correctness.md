# Task 15 — Foundation Correctness Sweep

**Wave:** 1 (must complete before all engine-touching waves; safe to do
before registry waves)

**Files you will touch:**

- `core/scheduler.py`
- `core/mix.py`
- `core/engine.py`
- `adapters/transforms.py`
- `tests/test_mix.py`, `tests/test_adapters.py`, `tests/test_engine.py`
- `docs/concepts/mix.md` if user-visible behavior changes

**Files you must NOT touch:** anything else. Registry expansion, new
options, etc. belong to later waves.

---

## Context

Curriculumkit MVP is shipped. Several small correctness issues were
identified during a post-MVP audit. This task fixes them as one atomic
change, without introducing any new public API.

## What to do

### 1. Remove dead branching in `core/scheduler.py`

`_resolve_stage` currently branches on `isinstance(stage, MixNode)` but
both branches return the same value. Collapse it:

```python
def _resolve_stage(stage):
    return stage
```

The `StageScheduler` indirection is fine; only the dead branch goes.

### 2. Fix `normalize_imagenet` in `adapters/transforms.py`

Today the registry maps both `normalize_0_1` and `normalize_imagenet` to
`_to_float_tensor`. Implement `normalize_imagenet` properly: ToTensor
followed by `transforms.Normalize(mean=[0.485, 0.456, 0.406],
std=[0.229, 0.224, 0.225])`. Greyscale inputs are out of scope — the
transform is named "imagenet" and is for 3-channel RGB.

Note: `nodes/vision/classification.cifar10.json` lists
`normalize_imagenet`, but the `input_schema.range` is `[0, 1]`. After
the fix, ImageNet normalization moves values outside `[0, 1]`. Two
options — pick whichever needs least change:

- Update the CIFAR-10 node's `range` to a wider interval that covers
  the normalised values (`[-3, 3]` is safe).
- Or, replace `normalize_imagenet` with `normalize_0_1` in the CIFAR-10
  node and document that ImageNet normalization is opt-in.

Document the resolution in the commit message.

### 3. Precompute cumulative offsets in `MixDataset`

`MixDataset.__getitem__` does an O(N_datasets) linear scan per sample.
Precompute `self._offsets` in `__init__` so lookup is O(log N_datasets)
via `bisect_right`. Behaviour unchanged.

### 4. Fix `auto_advance` semantics in `core/engine.py`

Reading engine.py:84, the condition
`eval_result.threshold_met or epoch == max_epochs or not auto_advance`
means `auto_advance=False` stops after epoch 1 — that is not what the
parameter name suggests, and is undocumented.

Decide and implement **one** of:

- **(A) Honor the name:** `auto_advance=False` means "do not advance to
  the next stage; stop the whole run after this stage completes." The
  loop still runs to threshold or max_epochs.
- **(B) Remove the parameter:** keep the current threshold/max_epochs
  semantics, delete `auto_advance` from the signature and docs.

Recommendation: **(B) remove it.** No test depends on it; the docs
mention it but only in passing. Removing is cleaner than redefining.
Update `docs/concepts/engine.md` and `docs/concepts/progression.md` if
they reference it. Note the removal in `docs/changelog.md`.

### 5. `_DefaultTrainer` device handling — leave for now

Do not touch `_DefaultTrainer`. The engine-ergonomics wave will rework
it together with `device=` and seed support. Adding a partial fix here
risks merge conflicts. Note this explicitly in your commit message so
the next agent knows.

## Tests

Update or add:

- `test_mix.py` — assert `MixDataset` lookup is correct after the
  offset refactor (existing tests already cover this; verify they
  still pass).
- `test_engine.py` — drop or update any test that asserted on
  `auto_advance` behaviour (skim before editing — there may be none).
- `test_adapters.py` — add a test that `resolve_transforms(["normalize_imagenet"])`
  produces a 3-channel-aware transform pipeline. Use a synthetic
  3-channel tensor; assert mean shifts by approximately the expected
  amount (or simply assert the resolved transform is not the same
  callable as `normalize_0_1`).

Run: `pytest -x -q`. All must pass.

## Docs

- `docs/concepts/mix.md` — no API change so probably no edit needed,
  but skim once.
- `docs/concepts/engine.md` — remove `auto_advance` mention if you go
  with option (B).
- `docs/changelog.md` — add an entry under an "Unreleased" section if
  one doesn't exist; create one if needed.

## Commit

One atomic commit:

```
Fix correctness issues: dead scheduler branch, normalize_imagenet mislabel,
MixDataset O(N) lookup, auto_advance semantics

- core/scheduler.py: remove dead MixNode branch in _resolve_stage
- adapters/transforms.py: normalize_imagenet now applies real ImageNet
  mean/std; CIFAR-10 node updated to [resolution as chosen]
- core/mix.py: MixDataset uses cumulative offsets + bisect for O(log N)
  index resolution
- core/engine.py: remove auto_advance (deprecated, was broken)

Defers default-trainer device handling to the engine-ergonomics wave.
```
