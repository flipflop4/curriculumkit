# Task 19 — Engine Memory and Cleanup Features

**Wave:** 3a (sequential after Waves 1 and 2 land)

**Blocks:** Tasks 20, 21 — they all touch `core/engine.py`.

**Files you will touch:**

- `core/engine.py`
- `core/__init__.py` (re-exports if you add new public symbols)
- `curriculumkit/__init__.py` (same)
- `core/checkpoint.py`
- `adapters/base.py` / `adapters/torchvision_adapter.py` (cleanup hook)
- `tests/test_engine.py` (probably renamed test additions)
- `docs/concepts/engine.md`
- `docs/concepts/callback.md` (for `on_epoch_end`, `on_run_complete`)
- New `docs/concepts/memory-and-cleanup.md`
- `docs/mkdocs.yml`

**Files you must NOT touch:** `nodes/*`, `core/evaluation.py`,
`core/mix.py`, adapters' core logic.

---

## Context

The user runs curriculumkit on memory-constrained machines. Currently:

- Every stage writes a full state-dict checkpoint to
  `~/.curriculum/checkpoints/<run_id>/` with no opt-out.
- Downloaded datasets stay in `~/.curriculum/data` forever.
- `checkpoint_dir` is hard-coded.

We need explicit knobs for disk and memory hygiene.

## What to add

### 1. `save_checkpoints` parameter

`save_checkpoints: bool | str = True`

- `True` (default): current behaviour, one per stage.
- `False`: skip checkpoint writes entirely. `StageResult.checkpoint_path`
  stays `None`. `save_checkpoint()` becomes a no-op.
- `"last"`: keep only the most recent stage's checkpoint; delete prior
  ones once a new one is written.

### 2. `checkpoint_dir` parameter

`checkpoint_dir: str | Path | None = None`

- `None` → current default `~/.curriculum/checkpoints`.
- Explicit path → use it directly. Create if missing.
- Plumb through `save_checkpoint()` in `core/checkpoint.py`.

### 3. `cleanup_datasets` parameter

`cleanup_datasets: str = "never"` — one of `"never" | "after_stage" | "after_run"`.

Mechanics:

- `"never"`: today's behaviour.
- `"after_stage"`: after each stage completes (including failure),
  delete the dataset files from `data_root` for that stage.
- `"after_run"`: after the run completes (success or failure), delete
  all dataset files this run touched.

Implementation:

- Add `BaseAdapter.cleanup(self)` — abstract method. `TorchvisionAdapter.cleanup`
  knows where torchvision stores its files (typically
  `<data_root>/<DatasetName>` or `<data_root>/<dataset>-batches-py` etc.)
  and removes that subtree.
- Engine tracks which adapters it built and which paths they touched.
- On stage completion (success path), call `adapter.cleanup()` if
  `cleanup_datasets == "after_stage"`.
- On run completion (success or failure), call all tracked cleanups if
  `cleanup_datasets == "after_run"`.
- Cleanup failure must be a warning, not a fatal error.

For mix stages, cleanup applies to each source adapter.

### 4. `cache_data_root` parameter

`cache_data_root: str | Path | None = None`

- Separate from `data_root`. Specifies a persistent cache that
  `cleanup_datasets` does NOT touch.
- If set, adapters prefer the cache for read and download into the
  cache. `data_root` becomes a working directory; cache directory is
  preserved.
- If unset, today's behaviour: everything goes to `data_root`.

This lets the user keep heavyweight datasets cached on a permanent
disk while running cleanup-aggressive experiments in scratch space.

Adapter changes: prefer the cache root if set; else `data_root`.

### 5. `on_epoch_end` callback

`on_epoch_end: Callable[[model, stage_id, epoch, metrics], object] | None`

- Fires after each epoch (after eval).
- Receives `(model, stage_id, epoch, epoch_metrics_dict)`.
- Same return contract as `on_stage_complete` — return model or dict
  with "model" key.
- Validate the signature like `on_stage_complete`.

Use case: `torch.cuda.empty_cache()`, custom logging, mid-stage model
modifications, early-stop logic the user writes themselves.

### 6. `on_run_complete` callback

`on_run_complete: Callable[[results, run_context], None] | None`

- Fires after the engine finishes (or fails). On failure, still
  invoked, with whatever results accumulated.
- Receives `(list[StageResult], dict)` where the dict contains
  `run_id`, `data_root`, `cache_data_root`, `checkpoint_dir`, and
  `error: Exception | None`.
- Return value ignored.

Use case: custom cleanup, upload checkpoints, log run summary.

## Engine signature

After this task, `CurriculumEngine.run` and `curriculum.run` accept
these new kwargs. Keep defaults backward-compatible (today's
behaviour is preserved unless the user opts in).

```python
def run(
    self,
    stages,
    model,
    train_ratio=0.8,
    progression_threshold=None,
    max_epochs=50,
    on_stage_complete=None,
    trainer=None,
    batch_size=32,
    data_root="~/.curriculum/data",
    # NEW:
    save_checkpoints=True,           # bool | "last"
    checkpoint_dir=None,
    cleanup_datasets="never",        # "never" | "after_stage" | "after_run"
    cache_data_root=None,
    on_epoch_end=None,
    on_run_complete=None,
):
```

(Ergonomics task 20 will add more knobs. Don't reorder; append.)

## Tests

Add to `tests/test_engine.py` (or a new `tests/test_engine_lifecycle.py`):

- `save_checkpoints=False` produces `StageResult` with
  `checkpoint_path=None` and no files written.
- `save_checkpoints="last"` keeps only the final stage's checkpoint
  after a two-stage run.
- `checkpoint_dir` writes to the given directory.
- `cleanup_datasets="after_stage"` calls a stubbed `adapter.cleanup`
  once per stage.
- `cleanup_datasets="after_run"` calls cleanups in reverse order at
  the end, even on failure.
- `cache_data_root` and `data_root` together: adapter receives both;
  cleanup_datasets does not delete `cache_data_root`.
- `on_epoch_end` fires once per epoch with the right signature.
- `on_run_complete` fires on success and on failure, with `error`
  populated on failure.
- Existing tests still pass.

Run: `pytest -x -q`.

## Docs

- Update `docs/concepts/engine.md` to mention these knobs and link out.
- Update `docs/concepts/callback.md` to document `on_epoch_end` and
  `on_run_complete`.
- New page `docs/concepts/memory-and-cleanup.md` — explain the three
  cleanup modes, when to use each, how `cache_data_root` interacts
  with `data_root`. Add navigation entry in `docs/mkdocs.yml`.
- Add an entry to `docs/changelog.md`.

## Commit

```
Add memory and cleanup features: save_checkpoints, cleanup_datasets,
cache_data_root, on_epoch_end, on_run_complete

- save_checkpoints accepts True/False/"last"; checkpoint_dir overrides
  default path
- cleanup_datasets controls per-stage or per-run dataset deletion
- cache_data_root separates persistent cache from working data root
- on_epoch_end and on_run_complete callbacks added with the same
  return contract as on_stage_complete
- New docs/concepts/memory-and-cleanup.md
```
