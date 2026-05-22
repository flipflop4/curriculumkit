# Task 20 — Engine Ergonomics

**Wave:** 3b (sequential after Task 19)

**Blocks:** Task 21.

**Files you will touch:**

- `core/engine.py`
- `core/__init__.py`, `curriculumkit/__init__.py` (re-exports)
- `adapters/torchvision_adapter.py` (num_workers, pin_memory plumb-through)
- `tests/test_engine.py` (or `tests/test_engine_ergonomics.py`)
- `docs/concepts/engine.md`
- `docs/concepts/progression.md`
- `docs/changelog.md`

**Files you must NOT touch:** `nodes/*`, `core/evaluation.py`,
`core/mix.py`, `adapters/transforms.py`.

---

## Context

The default trainer hardcodes Adam + CrossEntropyLoss, doesn't move
tensors to the model's device, and gives no way to tune learning rate,
schedule LR, early-stop, or set a global seed. The engine also doesn't
expose dataloader knobs (`num_workers`, `pin_memory`). Result: any
serious user has to write a full Trainer class for one-line changes.

## What to add

### 1. `device` parameter

`device: str | torch.device | None = None`

- `None` → autodetect via `torch.cuda.is_available()`.
- Otherwise use the passed device.
- The default trainer (renamed/reworked — see below) moves batches to
  the device.

### 2. `seed` parameter

`seed: int | None = None`

- `None` → today's behaviour (non-deterministic).
- Set: call `torch.manual_seed(seed)`, `torch.cuda.manual_seed_all(seed)`,
  set `random.seed`, set `numpy.random.seed` if numpy is importable.
- Plumb the seed into `TorchvisionAdapter`'s `random_split` generator
  (today it's hard-coded `manual_seed(42)`).

### 3. DataLoader knobs

`num_workers: int = 0`, `pin_memory: bool = False`,
`persistent_workers: bool = False`, `prefetch_factor: int | None = None`.

- Pass through to the dataloaders the engine constructs.
- For the mix stage path, the same knobs apply to the
  outer `DataLoader(MixDataset, ...)`.

### 4. Default-trainer ergonomics

Rebuild `_DefaultTrainer`:

- Accepts `lr`, `weight_decay`, `optimizer_factory`, `loss_fn`,
  `lr_scheduler_factory`, `device`.
- Defaults preserve today's behaviour for backward compat: Adam, CE,
  lr=1e-3, no weight decay, no scheduler.
- Moves observations and targets to the model's device every batch.

Engine signature additions:

- `lr: float = 1e-3`
- `weight_decay: float = 0.0`
- `optimizer_factory: Callable[[parameters], Optimizer] | None = None`
- `loss_fn: Callable | None = None`  (default `CrossEntropyLoss()`)
- `lr_scheduler_factory: Callable[[Optimizer], LRScheduler] | None = None`

If the user passes their own `trainer=`, these are not applied — the
user's trainer owns everything (as today). If they don't,
`_DefaultTrainer` uses these.

### 5. Early stopping

`early_stopping_patience: int | None = None`,
`early_stopping_delta: float = 0.0`.

- If `patience` is set, track the best validation score per stage.
- Stop the stage when the score has failed to improve by at least
  `delta` for `patience` consecutive epochs.
- `threshold_met` semantics unchanged — early stop is independent.

### 6. `progression_threshold` accepts a list

`progression_threshold: float | list[float | None] | None = None`

- Float (current behaviour): apply to all stages.
- List: per-stage threshold. `None` entries fall back to the node's
  declared threshold. Length must match `len(stages)` — else
  `CurriculumConfigError`.

### 7. Print and return run identifier

- Print `[curriculumkit] run_id: <uuid>` at the start of the run.
- Expose `run_id` on the engine instance after `.run()` returns, so
  the user can locate checkpoints/traces. (Trace task 21 will use this.)
- Consider returning a richer object later, but for now keep the
  `list[StageResult]` return.

### 8. Remove `auto_advance`

Task 15 should have removed `auto_advance`. If it didn't (because Task
15 chose option A), keep the existing semantics and document them
clearly here. Coordinate based on what landed.

## Tests

Add to `tests/test_engine.py` or new `test_engine_ergonomics.py`:

- `seed` produces deterministic split between two adapters with the
  same node spec.
- `device="cpu"` forces CPU even if CUDA is available (skippable if
  CUDA is unavailable).
- `num_workers=2` propagates to dataloaders (inspect with
  `dataloader.num_workers`).
- `lr=0.1` is reflected on the default optimizer's param group.
- `optimizer_factory` overrides the optimizer.
- `loss_fn` overrides the loss.
- `lr_scheduler_factory` is called once per epoch (use a fake that
  records calls).
- `early_stopping_patience` halts a non-improving stage.
- `progression_threshold=[None, 0.5]` uses node default for stage 0,
  0.5 for stage 1.
- `progression_threshold=[0.5, 0.5, 0.5]` against a two-stage run
  raises `CurriculumConfigError`.

Run: `pytest -x -q`.

## Docs

- Update `docs/concepts/engine.md` with the new knobs. Include a
  "common ergonomics" example showing `device`, `seed`, `lr`.
- Update `docs/concepts/progression.md` to document
  `early_stopping_*` and the list form of `progression_threshold`.
- Add entry to `docs/changelog.md`.

## Commit

```
Add ergonomics: device, seed, dataloader knobs, lr/loss/optimizer hooks,
early stopping, per-stage thresholds

- _DefaultTrainer now device-aware and configurable without subclassing
- seed propagates to torch, numpy, random, and TorchvisionAdapter split
- num_workers/pin_memory/persistent_workers/prefetch_factor pass through
- early_stopping_patience/delta cap non-improving stages
- progression_threshold accepts a per-stage list
- run_id printed at start and exposed on the engine instance
```
