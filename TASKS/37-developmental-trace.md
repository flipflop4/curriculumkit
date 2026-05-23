# Task 37 — Developmental Trace Events

**Status:** ✅ complete
**Wave:** 0
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Tasks 33, 34 complete. Read `TASKS/HANDOFF-DEVELOPMENTAL-HARNESS.md`.

## Goal

Extend the existing JSONL trace (`core/trace.py` / `trace.jsonl`) with event types needed to evaluate developmental curves. Without this, Wave A probes have nowhere to write their findings and `expected_curve` (Task 32) is unenforceable.

The trace is *append-only* JSONL — each event is one line, one JSON object, with a stable `type` field. No event type ever changes shape after this task; future fields are added by introducing a new event type.

## Required Changes

### 1. Trace event types

Add these event-type strings and their schemas, in `core/trace.py`:

- `checkpoint_metric` — `{type, ts, run_id, stage, step, metric, value}`. Emitted at every metric evaluation. Enables checkpoint-indexed ability curves.
- `surprise` — `{type, ts, run_id, stage, step, sample_id, surprise_value}`. Emitted whenever a probe queries `SupportsSurprise` (Task 33).
- `memory_write` — `{type, ts, run_id, stage, step, provenance, content_hash}`. Emitted on `SupportsMemoryWrite.write_memory()`.
- `memory_read` — `{type, ts, run_id, stage, step, query_hash, k, hit_count}`.
- `routing_summary` — `{type, ts, run_id, stage, step, experts_active, weights, entropy}`. Emitted at most once per step from `SupportsRoutingTrace`.
- `expert_event` — `{type, ts, run_id, stage, step, kind, expert_ids}` where `kind ∈ {"spawn", "prune", "merge", "freeze"}`.
- `capability_check` — `{type, ts, run_id, stage, required, present, missing}`. Emitted at stage entry by the engine (Task 33 already established the check).
- `developmental_curve_point` — `{type, ts, run_id, stage, checkpoint, metric, value, expected_shape}`. The fingerprint that lets a downstream analyzer compare actual vs `expected_curve`.

All events share `type` (string), `ts` (ISO-8601 string), `run_id` (string). Anything else listed above is event-specific.

### 2. Helper module: `core/trace_events.py`

Functions for emitting each event with the right shape. Example:

```python
def emit_surprise(trace, *, stage: str, step: int, sample_id: str, surprise_value: float) -> None:
    trace.write({
        "type": "surprise",
        "ts": _now(),
        "run_id": trace.run_id,
        "stage": stage,
        "step": step,
        "sample_id": sample_id,
        "surprise_value": surprise_value,
    })
```

The point of these helpers is so probes (Wave A) can't accidentally write malformed events.

### 3. Engine wiring

- `capability_check` is emitted by the engine itself at the start of every stage (Task 33 already computes the values).
- `expert_event` for `"freeze"` is emitted by the existing `freeze_module` consolidation callback. Other kinds are emitted by future code.
- `routing_summary` is emitted at the end of each evaluation if the model provides `SupportsRoutingTrace`. Same for `expert_trace` → `expert_event` (kind `"spawn"`/`"prune"`/etc. as reported by the model).

### 4. Analyzer (read-only)

New file: `core/trace_analysis.py`. One function for now:

```python
def developmental_curve(trace_path: Path, stage: str, metric: str) -> list[tuple[int, float]]:
    """Read a trace.jsonl and return (checkpoint, value) pairs for the given (stage, metric)."""
```

This is the seed of what Wave A probes will need. Keep it tiny.

### 5. Documentation

- Update `docs/concepts/trace.md` (or create it if absent): list every event type with its fields.
- `docs/adr/006-developmental-trace-events.md`: why append-only JSONL with stable event types, why we don't migrate event shapes (we add new types instead), why we don't write a binary format.
- Update `docs/contributing/dataset-runbook.md` (or the equivalent runbook) with a note: trace files now contain developmental events; do not edit them by hand.

## Tests

- `tests/test_trace_events.py`:
  - Each helper produces a JSONL line parseable as a single JSON object with the documented fields.
  - `developmental_curve()` returns sorted, deduped (checkpoint, value) pairs for a synthetic trace.
  - Capability-check events fire exactly once per stage start.

## Commit Plan

1. `core/trace_events.py`, schema constants in `core/trace.py`, engine wiring, tests.
2. `core/trace_analysis.py` + analyzer test.
3. Docs + ADR 006.

## Done When

- Every listed event type is emittable through a helper.
- `developmental_curve()` returns the right shape for a synthetic trace.
- ADR 006 exists.
- All existing trace tests pass unchanged.
