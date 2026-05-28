# Task 41 — Calibration Probe (`self.calibration.batch_accuracy_prediction.v1`)

**Status:** ✅ Phase 1 complete · ⏳ Phase 2 deferred
**Wave:** A
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Task 40 (base model) complete. Read Task 33 (`SupportsConfidence`), Task 37 (trace events), and `PLANNING/wave_a_architecture.md`.

## Goal

Implement the calibration probe. The model predicts its own batch accuracy
before seeing the actual labels (via `SupportsConfidence.predict_confidence`);
the harness logs the actuals; the probe scores Expected Calibration Error
(ECE) over checkpoint trajectories.

This is the simplest Wave A probe — it's a sanity check on whether the
model's halting head produces a confidence signal that has any relationship
to its own correctness.

## Deliverables

1. Node JSON: `nodes/self/calibration.batch_accuracy_prediction.v1.json`. Passes `curriculumkit-sdk validate`.
2. Probe code: `probes/calibration.py` — `run_calibration_probe(model, dataset, trace, stage, checkpoint) -> dict`.
3. Phase 1 verification test: `tests/test_calibration_probe.py` — instantiate a tiny model, run the probe end-to-end, confirm it returns a finite ECE and emits the right trace events.

## How the probe works

For each batch in the probe dataset:

1. Model emits `predict_confidence(batch) -> (B,) ∈ [0, 1]`.
2. Harness has the ground-truth label and computes the per-sample correctness signal: `correct ∈ {0, 1}^B`.
3. The probe bins (confidence, correctness) into 10 buckets and computes ECE = sum over buckets of (bucket_size / total) * |mean_confidence - mean_correctness|.

The probe emits:
- `developmental_curve_point` per checkpoint, with `metric="ece"` and `expected_shape="monotonic_rise"` (ECE should *decrease* as the model improves; the curve we want is `1 - ECE`).
- `checkpoint_metric` for `ece`, `mean_confidence`, `mean_correctness`.
- `capability_check` (already emitted by the engine — we don't double-emit).

## Phase 1 verification (this session)

Run the probe against a single random-weight tiny checkpoint:

- The probe runs end-to-end without error.
- It returns a finite ECE value (the actual value is uninformative on a
  random-weight model — the point is that the probe runs).
- The trace file contains the expected event types.

The probe walltime budget against the tiny model on local hardware is under
**10 minutes per checkpoint**. The Phase 1 verification probe uses a small
sample (~256 samples × ~10 batches) and runs in well under a minute.

## Phase 2 done when (training run, deferred)

- ECE is computed against real labels on a held-out probe set drawn from
  the training distribution.
- The ECE curve is monotonic-decreasing on a real training run on the
  `wave_a`-scale model.
- Per-checkpoint walltime is documented and stays under 10 minutes on 8×H100.

## Notes for implementers

- The model's `predict_confidence` returns *per-batch* floats, not per-sample.
  For the calibration probe, we run one batch at a time and treat the batch
  confidence as the per-sample confidence for the items in that batch. This
  is a simplification — Phase 2 may add a per-sample confidence head.
- The probe does **not** require the model to be in eval mode beyond what
  `predict_confidence` already enforces.
- The probe runs with `memory_writes_enabled=False` (Q4 in `wave_a_architecture.md`).
