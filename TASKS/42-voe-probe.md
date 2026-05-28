# Task 42 — Violation-of-Expectation Probe (`world.violation_expectation.v1`)

**Status:** ✅ Phase 1 complete · ⏳ Phase 2 deferred
**Wave:** A
**Branch:** `developmental-self-awareness-curriculum`
**Prerequisites:** Task 40 (base model) complete. Read Task 33 (`SupportsSurprise`), Task 37 (trace events), `PLANNING/wave_a_architecture.md` §Q3.

## Goal

Implement the violation-of-expectation (VoE) probe using LeWM as the latent
encoder, per `PLANNING/wave_a_architecture.md` §Q3. Takes paired short video
clips — one physically possible, one physically impossible — and measures
latent surprise as `||z_t - predicted_z_t||` normalized by SIGReg variance.

## Deliverables

1. Node JSON: `nodes/world/violation_expectation.v1.json`. Passes `curriculumkit-sdk validate`.
2. LeWM implementation: `models/lewm.py` — a small JEPA-style encoder + predictor + SIGReg loss. ~5–15M params at "wave_a" scale; proportionally smaller at "tiny".
3. Synthetic physics clip generator: `probes/synthetic_physics.py` — procedurally generated paired clips. The "possible" case is a ball moving with constant velocity (optionally behind an occluder); the "impossible" case teleports the ball.
4. Probe code: `probes/voe.py` — `run_voe_probe(model, lewm_encoder, clips, trace, stage, checkpoint) -> dict`.
5. Phase 1 verification: `tests/test_voe_probe.py` — train tiny LeWM on synthetic clips, freeze it, run the probe against a tiny WaveAModel checkpoint, confirm it emits surprise events.

## How the probe works

**One-time setup** (not per-checkpoint):

1. Generate a small BabyView-style slice of synthetic physics clips.
2. Train LeWM from scratch on this slice (a few hundred steps of JEPA prediction with SIGReg).
3. Freeze LeWM. This frozen encoder is the latent target for all subsequent probe measurements.

**Per-checkpoint measurement pass**:

For each (possible, impossible) clip pair:

1. Encode all frames through frozen LeWM to get latent trajectories `z_0, z_1, ..., z_T`.
2. The development model under test predicts `z_{t+1}` from `z_t` (the prediction head is on the development model — for Wave A, we simulate this via `SupportsSurprise.estimate_surprise(observation=clip_frame_bytes)` and read the resulting drift signal).
3. Compute surprise = `||z_t - predicted_z_t||` / `sqrt(SIGReg_variance)`.
4. Score possible vs impossible separation.

The probe emits:

- `surprise` events per clip (with sample_id = clip id).
- `developmental_curve_point` per checkpoint with `metric="voe_separation"` and `expected_shape="monotonic_rise"`.
- `checkpoint_metric` for the aggregate.

## LeWM setup (one-time, not per-checkpoint)

LeWM is small (15M params at full scale; ~1M at tiny). The 10-minute
per-checkpoint walltime budget applies *only* to the measurement pass —
the LeWM training step is a separate, one-time setup that does not run
inside the per-checkpoint loop.

LeWM training uses:

- An encoder: convolutional network producing a latent vector per frame.
- A predictor: linear head from `z_t` to `predicted_z_{t+1}`.
- A loss: `||z_{t+1} - predicted_z_{t+1}||^2 + λ * SIGReg(z)`, where SIGReg is the singular-value regularizer from LeWM (arxiv:2603.19312) — applied to the spread of latent singular values.
- Frozen post-training; `requires_grad_=False`.

## Phase 1 verification (this session)

- Generate a handful of synthetic clips (10 possible, 10 impossible).
- Train tiny LeWM for a few hundred steps on the possible clips only (the
  impossible clips are held out for evaluation).
- Freeze the LeWM encoder.
- Run the probe against a single random-weight tiny WaveAModel checkpoint.
- Verify the probe emits `surprise` and `developmental_curve_point` events.

**Non-chance separation between possible/impossible is not a Phase 1
requirement** — that is a Phase 2 training goal. Phase 1 only verifies the
pipeline runs end-to-end on a random-weight model.

## Phase 2 done when (training run, deferred)

- Score against the IntPhys 2 format for external calibration (`arxiv:2506.09849`).
  Current models hit ~50% (chance) — non-trivial separation is publishable.
- Surprise separation between possible and impossible is statistically
  significant on a held-out clip set for the trained `wave_a`-scale model.
- Per-checkpoint walltime stays under 10 minutes on 8×H100.

## Notes for implementers

- `near_train` is empty in the Wave A node JSON. It will reference the
  BabyView-style visual diet training node (e.g., `world.visual_diet.babyview_style.v1`)
  once that node is created in Wave B. Self-referencing the probe as its
  own near-train node is circular and was a bug in the first draft.
- LeWM lives in `models/lewm.py` (separate from `WaveAModel`).
- The synthetic physics clips are *grayscale* 2D for Phase 1 — a single
  moving disc on a background. Phase 2 may use BabyView-style natural video.
- The probe uses the WaveAModel's `estimate_surprise` to derive its surprise
  signal — this couples the probe to the model's `SupportsSurprise` contract.
  The LeWM encoder provides the *target* latent space against which surprise
  is normalized; the model provides the latent drift.
