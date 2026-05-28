# Task 44 — Routing / Depth / MAG Trace Summarizer

**Status:** ✅ Phase 1 complete · ⏳ Phase 2 deferred
**Wave:** A
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Task 37 (trace events). The summarizer runs against any
trace file that contains `routing_summary`, `expert_event`, and `checkpoint_metric`
events — it does not require a trained model.

## Goal

Build an offline analysis utility that reads a JSONL trace file and produces:

- **(a) Recurrence-depth curves per checkpoint** — how many Loop unrolls did
  the model use, over training time.
- **(b) Expert activation frequency heatmap per knowledge domain** — which
  experts fire most often on which content.
- **(c) MAG gate-weight distribution over time** — how much is the model
  relying on its persistent-memory branch vs its core branch, as a function
  of training progress.

## Deliverables

1. `core/trace_summary.py` — the offline summarizer. Takes a path to a trace
   file and an output directory; writes a JSON summary plus matplotlib
   figures (PNG).
2. Synthetic trace generator: `core/trace_summary.py:make_synthetic_trace`
   — a test fixture that produces a trace file with the right schema. Lets
   the test suite catch regressions if the trace event schema changes.
3. Test: `tests/test_trace_summary.py` — generates a synthetic trace, runs
   the summarizer, verifies all three outputs exist and have plausible
   shape.

## Output contract

```
summary.json
  {
    "checkpoints": [...],
    "recurrence_depth": {<checkpoint>: <mean_unrolls>, ...},
    "expert_activation_per_domain": {
      <domain>: {<expert_id>: <count>, ...},
      ...
    },
    "mag_gate_weights_over_time": [
      {"checkpoint": ..., "core": ..., "contextual": ..., "persistent": ...},
      ...
    ]
  }
recurrence_depth.png       # (a)
expert_heatmap.png         # (b)
mag_gate_distribution.png  # (c)
```

## Trace event consumption

The summarizer expects:

- `checkpoint_metric` events with `metric ∈ {"recurrence_depth", "mag_gate_core", "mag_gate_contextual", "mag_gate_persistent"}` — provide the time-series signals.
- `routing_summary` events — `experts_active`, `weights`, `entropy`. May
  include an optional `knowledge_domain` field. If absent, the summarizer
  treats them as `"unknown"`.
- `expert_event` events (kind ∈ `{"spawn", "prune", "merge", "freeze"}`) —
  enumerated in the summary but not yet plotted.

The synthetic trace generator emits all of the above with plausible
structure, so the test exercises the full reader.

## Phase 1 verification (this session)

- Generate a small synthetic trace (a few dozen events of each type).
- Run the summarizer.
- Confirm `summary.json` parses; recurrence-depth curve has the right
  number of checkpoints; expert heatmap has the right shape; MAG gate
  distribution has the right number of time points.
- All matplotlib figures are saved to disk and are non-empty.

The synthetic trace generator lives in the same module as the summarizer
so it can serve as the test's fixture *and* document the expected event
schema in one place.

## Phase 2 done when (training run, deferred)

- The summarizer runs on a real training trace.
- The recurrence-depth curve, expert heatmap, and MAG gate distribution
  are all interpretable and the figures are readable at the resolution
  produced.
- The summarizer is integrated into the post-training analysis pipeline.

## Notes for implementers

- matplotlib is the existing plotting library in the project. No new
  dependency.
- The summarizer is purely offline — it does not import the model or any
  GPU-dependent modules.
- If the trace contains *no* events of a given type (e.g., no `expert_event`),
  the summarizer produces empty plots and notes the absence in `summary.json`.
  It does not error.
