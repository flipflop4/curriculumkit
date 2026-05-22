# Task 21 — Trace Logging and Resume

**Wave:** 3c (sequential after Tasks 19 and 20)

**Files you will touch:**

- `core/engine.py`
- `core/checkpoint.py`
- New `core/trace.py`
- `core/__init__.py`, `curriculumkit/__init__.py`
- `tests/test_engine.py` (or new `tests/test_trace.py`, `tests/test_resume.py`)
- `docs/concepts/engine.md`
- New `docs/concepts/trace-logging.md`
- `docs/mkdocs.yml`
- `docs/changelog.md`

**Files you must NOT touch:** `adapters/*`, `nodes/*`, `core/evaluation.py`,
`core/mix.py`.

---

## Context

There is no persistent record of a curriculum run beyond per-stage
state-dict checkpoints. We want:

1. A structured JSONL trace for analysis and reproducibility.
2. Resume-from-checkpoint so an interrupted multi-stage run can
   continue without restarting.

## What to add

### 1. Trace logging

Default trace path:
`<checkpoint_root>/runs/<run_id>/trace.jsonl`

where `checkpoint_root = checkpoint_dir or ~/.curriculum/checkpoints`.

A new module `core/trace.py` exposes a `TraceWriter` with:

- `start_run(run_id, config: dict)` — emits a `run_start` event with
  the full normalised config (stage IDs, all engine params, schema
  versions). Sensitive callbacks are stored only as `repr(callable)`.
- `start_stage(stage_index, stage_id, node_version)` → `stage_start`
- `epoch(stage_id, epoch, train_loss, val_metric, val_score, ...)` → `epoch`
- `end_stage(stage_id, threshold_met, epochs_run, evaluation_seconds, ...)` → `stage_end`
- `end_run(success: bool, error: str | None)` → `run_end`

Each event is one JSON object per line. Required keys: `event`,
`timestamp_iso`, plus event-specific fields. `timestamp_iso` is UTC
ISO 8601.

Engine integration:

- Construct the writer at the top of `.run()`.
- Pass it through stage execution.
- Always close cleanly (try/finally).

New engine param: `trace_dir: str | Path | None = None`, default
None (uses the path above). Pass `False` to disable tracing entirely.

### 2. Resume

New engine param:
`resume_from: str | Path | None = None`

Accepts:

- A `run_id` string (8+ hex chars) → find under `checkpoint_root/<run_id>/`.
- A path to a directory → use as the run root.
- A path to a single `.pt` checkpoint file → infer the stage from it.

Semantics:

- Engine reads `trace.jsonl` (if present) to determine which stages
  completed. Resumes from the first stage in the supplied `stages`
  list that has no completed stage_end event AND whose node_id
  matches the next-expected position.
- Loads the most recent completed stage's checkpoint into `model`
  via `load_checkpoint` (already exists in `core/checkpoint.py`).
- If the supplied stage list diverges from the recorded run
  (different stage IDs, different order), raise
  `CurriculumConfigError("Stage list does not match resumed run …")`.
- Continues writing to the SAME trace file (append mode) with a
  `run_resumed` event.

If `resume_from` is set but no matching run is found, raise
`CurriculumConfigError`.

### 3. Public helper

Expose a small helper in `curriculumkit/__init__.py`:

```python
def list_runs(checkpoint_dir=None) -> list[dict]:
    """Return summaries of past runs found in checkpoint_dir."""
```

Returns a list of `{run_id, started_at, stages, success}` summaries
by reading each run's trace.jsonl. Useful for users and for the
`sdk run` / `sdk list-runs` CLI in Task 23.

## Tests

Add to `tests/test_trace.py` and `tests/test_resume.py`:

**Trace tests:**

- A two-stage run produces a trace with `run_start`, two pairs of
  `stage_start`/`stage_end`, and per-epoch `epoch` events.
- Each line is valid JSON with `event` and `timestamp_iso` keys.
- `trace_dir=False` produces no trace file.
- A failing stage emits a `run_end` event with `success: false` and
  the error string.

**Resume tests:**

- `resume_from=<run_id>` after a 2-stage run that completed only
  stage 1 picks up at stage 2 (use monkeypatch to truncate the first
  run mid-way).
- `resume_from` with a checkpoint path also works.
- `resume_from` with a mismatched stage list raises
  `CurriculumConfigError`.
- `list_runs()` returns the expected summaries after one run.

Run: `pytest -x -q`.

## Docs

- New `docs/concepts/trace-logging.md` — what events look like, where
  the file lives, how to parse it.
- Update `docs/concepts/engine.md` to mention `resume_from`,
  `trace_dir`, and `list_runs`.
- Add the new page to `docs/mkdocs.yml`.
- Changelog entry.

## Commit

```
Add structured trace logging and resume-from-checkpoint

- core/trace.py emits JSONL events for run/stage/epoch lifecycle
- Engine writes trace to <checkpoint_root>/runs/<run_id>/trace.jsonl
- trace_dir=False disables tracing
- resume_from=run_id|dir|checkpoint_path picks up an interrupted run
- list_runs() helper summarises past runs
- New docs/concepts/trace-logging.md
```
